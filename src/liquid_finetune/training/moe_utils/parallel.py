import logging

import torch
import torch.distributed as dist

from liquid_finetune.distribution.distributed_configs import (
    resolve_fsdp_cpu_offload,
    resolve_reshard_after_forward,
)
from liquid_finetune.distribution.parallelism import (
    create_device_mesh,
    expert_parallel_config,
)
from liquid_finetune.training.moe_utils.ep_runtime import (
    apply_ep_to_model,
    apply_fsdp2,
    log_cuda_memory,
    shard_experts,
)
from liquid_finetune.training.moe_utils.losses import (
    MoETrainingConfig,
    apply_moe_losses,
)
from liquid_finetune.training.moe_utils.memory_trace import write_memory_trace_event

logger = logging.getLogger(__name__)


def resolve_moe_parallel_mode(train_config: dict, *, uses_peft: bool):
    raw = train_config.get("moe_training", {})
    config = MoETrainingConfig.from_dict(raw)
    ep_size = int(raw.get("expert_parallel_size", 1) or 1)
    use_fsdp2 = not uses_peft and ep_size == 1 and dist.is_initialized()
    return config, ep_size, use_fsdp2


def prepare_moe_models(
    model,
    *,
    reference_model=None,
    moe_config: MoETrainingConfig,
    ep_size: int,
    use_fsdp2: bool,
    execution_plan=None,
):
    use_ep = ep_size > 1
    if use_ep or use_fsdp2:
        distributed_barrier()

    if use_ep:
        if execution_plan is None:
            raise ValueError("Expert parallel training requires an ExecutionPlan")
        num_experts = _num_experts(model)
        if not num_experts:
            raise ValueError(
                "Expert parallelism requires model.config.num_experts to be set"
            )
        mesh = create_device_mesh(execution_plan)
        ep_config = expert_parallel_config(mesh, num_experts=num_experts)
        for item in (model, reference_model):
            if item is not None:
                shard_experts(item, ep_config)
                apply_ep_to_model(item, ep_config, moe_config=moe_config)
        write_memory_trace_event("after_shard_experts", always=True)
        log_cuda_memory("after_shard_experts", summary=True)
        return ep_config, mesh

    for item in (model, reference_model):
        if item is not None:
            apply_moe_losses(item, moe_config)
    if not use_fsdp2:
        return None, None
    if execution_plan is None:
        raise ValueError("Distributed MoE FSDP2 requires an ExecutionPlan")
    mesh = create_device_mesh(execution_plan)
    return None, mesh


def apply_moe_fsdp2(model, *, ep_config, mesh, use_fsdp2: bool, train_config: dict):
    if ep_config is not None:
        reshard = resolve_reshard_after_forward(train_config, default=False)
        logger.info("Applying EP FSDP2 with reshard_after_forward=%s", reshard)
        model = apply_fsdp2(model, mesh["dp"], reshard_after_forward=reshard)
    elif use_fsdp2:
        reshard = resolve_reshard_after_forward(train_config, default=True)
        cpu_offload = resolve_fsdp_cpu_offload(train_config)
        logger.info(
            "Applying DP FSDP2 with reshard_after_forward=%s cpu_offload=%s",
            reshard,
            cpu_offload,
        )
        model = apply_fsdp2(
            model,
            mesh,
            reshard_after_forward=reshard,
            cpu_offload=cpu_offload,
        )
    else:
        return model

    write_memory_trace_event("after_apply_fsdp2", always=True)
    log_cuda_memory("after_apply_fsdp2", summary=True)
    return model


def replicate_batch_across_ep(inputs: dict, ep_config: dict) -> dict:
    ep_group = ep_config["ep_group"]
    src_rank = dist.get_process_group_ranks(ep_group)[0]
    device = torch.cuda.current_device()
    is_src = dist.get_rank() == src_rank

    for key, value in inputs.items():
        if not isinstance(value, torch.Tensor):
            continue
        value = value.to(device)
        shape = torch.tensor(value.shape, device=device, dtype=torch.long)
        dist.broadcast(shape, src=src_rank, group=ep_group)
        if not is_src:
            value = torch.empty(tuple(shape.tolist()), device=device, dtype=value.dtype)
        dist.broadcast(value, src=src_rank, group=ep_group)
        inputs[key] = value
    return inputs


def distributed_barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _num_experts(model) -> int | None:
    config = getattr(model, "config", None)
    for candidate in (
        config,
        getattr(config, "text_config", None),
        getattr(config, "language_config", None),
    ):
        value = getattr(candidate, "num_experts", None)
        if value:
            return int(value)
    return None
