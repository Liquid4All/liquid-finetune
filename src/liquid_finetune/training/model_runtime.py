from dataclasses import dataclass, replace
from typing import Any

from liquid_finetune.checkpointing.model_loading import is_moe_model
from liquid_finetune.training.moe_utils.parallel import (
    apply_moe_fsdp2,
    distributed_barrier,
    prepare_moe_models,
    resolve_moe_parallel_mode,
)


@dataclass(frozen=True)
class ModelRuntime:
    is_moe: bool = False
    moe_config: Any | None = None
    expert_parallel_size: int = 1
    use_fsdp2: bool = False
    ep_config: dict | None = None
    mesh: Any | None = None

    @property
    def manual_sharded(self) -> bool:
        return self.expert_parallel_size > 1 or self.use_fsdp2


def resolve_model_runtime(
    model,
    train_config: dict,
    *,
    uses_peft: bool,
    execution_plan=None,
) -> ModelRuntime:
    model_is_moe = is_moe_model(model)
    requested_ep = int(
        train_config.get("moe_training", {}).get("expert_parallel_size", 1) or 1
    )
    if execution_plan is not None:
        requested_ep = execution_plan.expert_parallel_size
    if requested_ep > 1 and not model_is_moe:
        raise ValueError("expert_parallel_size > 1 requires an MoE model")
    if not model_is_moe:
        return ModelRuntime()

    _validate_moe_config(train_config.get("moe_training", {}))
    moe_config, ep_size, use_fsdp2 = resolve_moe_parallel_mode(
        train_config, uses_peft=uses_peft
    )
    return ModelRuntime(
        is_moe=True,
        moe_config=moe_config,
        expert_parallel_size=ep_size,
        use_fsdp2=use_fsdp2,
    )


def prepare_model_parallelism(
    state: ModelRuntime,
    model,
    *,
    reference_model=None,
    execution_plan=None,
) -> ModelRuntime:
    if not state.is_moe:
        return state
    ep_config, mesh = prepare_moe_models(
        model,
        reference_model=reference_model,
        moe_config=state.moe_config,
        ep_size=state.expert_parallel_size,
        use_fsdp2=state.use_fsdp2,
        execution_plan=execution_plan,
    )
    return replace(state, ep_config=ep_config, mesh=mesh)


def apply_model_parallelism(model, state: ModelRuntime, train_config: dict):
    if not state.is_moe:
        return model
    return apply_moe_fsdp2(
        model,
        ep_config=state.ep_config,
        mesh=state.mesh,
        use_fsdp2=state.use_fsdp2,
        train_config=train_config,
    )


def synchronize_model_runtime(state: ModelRuntime) -> None:
    if state.is_moe:
        distributed_barrier()


def _validate_moe_config(config: dict) -> None:
    if config.get("capacity_factor") is None and config.get("token_drop_policy") in (
        None,
        "probs",
    ):
        return
    raise ValueError(
        "MoE training currently supports uncapped routing only. "
        "Remove capacity_factor/token_drop_policy from moe_training."
    )
