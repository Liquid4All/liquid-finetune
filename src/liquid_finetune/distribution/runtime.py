from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable

import torch

from liquid_finetune.distribution.plan import (
    ExecutionPlan,
    probe_runtime,
    resolve_execution,
    write_run_manifest,
)


Identity = Callable[[Any], Any]


@dataclass(frozen=True)
class Runtime:
    device: torch.device
    rank: int
    world_size: int
    prepare_trainer: Identity
    report: Callable[[dict[str, Any]], None]


@dataclass(frozen=True)
class TrainContext:
    config: dict[str, Any]
    plan: ExecutionPlan
    runtime: Runtime
    train_dataset: Any
    eval_dataset: Any | None = None


def local_runtime() -> Runtime:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return Runtime(
        device=device,
        rank=0,
        world_size=1,
        prepare_trainer=_identity,
        report=lambda metrics: None,
    )


def ray_train_runtime() -> Runtime:
    from ray import train
    from ray.train.huggingface.transformers import prepare_trainer
    from ray.train.torch import get_device

    from liquid_finetune.distribution.ray_runtime import (
        is_single_visible_rocm_worker,
    )

    context = train.get_context()
    if is_single_visible_rocm_worker():
        os.environ["LOCAL_RANK"] = "0"
        os.environ["ACCELERATE_TORCH_DEVICE"] = "cuda:0"
        device = torch.device("cuda:0")
    else:
        device = get_device()
    if device.type == "cuda":
        torch.cuda.set_device(device)

    return Runtime(
        device=device,
        rank=context.get_world_rank(),
        world_size=context.get_world_size(),
        prepare_trainer=prepare_trainer,
        report=lambda metrics: train.report(metrics=metrics, checkpoint=None),
    )


def ray_worker_main(worker_config: dict[str, Any]) -> Any:
    from ray import train

    from liquid_finetune.data_loading.ray_data_utils import ray_dataset_to_hf
    from liquid_finetune.distribution.ray_runtime import worker_process_setup_hook
    from liquid_finetune.training import worker_main

    worker_process_setup_hook()
    runtime = ray_train_runtime()
    if runtime.rank != 0:
        import datasets

        datasets.disable_progress_bars()
    train_dataset = ray_dataset_to_hf(train.get_dataset_shard("train"))
    try:
        eval_shard = train.get_dataset_shard("eval")
    except KeyError:
        eval_shard = None
    eval_dataset = ray_dataset_to_hf(eval_shard)

    config = dict(worker_config)
    provisional_plan = ExecutionPlan.from_dict(config.pop("_execution_plan"))
    plan, runtime_info = _finalize_ray_plan(config, runtime, provisional_plan)
    if runtime.rank == 0:
        write_run_manifest(
            config["train_config"]["output_dir"],
            plan=plan,
            runtime_info=runtime_info,
        )
    return worker_main(
        TrainContext(
            config=config,
            plan=plan,
            runtime=runtime,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
        )
    )


def _identity(value: Any) -> Any:
    return value


def _finalize_ray_plan(
    config: dict[str, Any], runtime: Runtime, provisional: ExecutionPlan
) -> tuple[ExecutionPlan, dict[str, Any]]:
    facts = probe_runtime()
    facts["visible_accelerator_count"] = facts["accelerator_count"]
    facts["accelerator_count"] = runtime.world_size
    facts["world_size"] = runtime.world_size

    comparable = {
        "accelerator_family": facts.get("accelerator_family"),
        "accelerator": [
            {
                "name": item.get("name"),
                "architecture": item.get("architecture"),
                "compute_capability": item.get("compute_capability"),
            }
            for item in facts.get("accelerators", [])
        ],
        "torch": facts.get("torch"),
        "runtime": facts.get("runtime"),
        "packages": facts.get("packages"),
    }
    if torch.distributed.is_initialized():
        gathered = [None] * runtime.world_size
        torch.distributed.all_gather_object(gathered, comparable)
        if any(item != gathered[0] for item in gathered[1:]):
            raise RuntimeError(f"Ray workers have incompatible runtimes: {gathered}")

    job_view = {
        "training_type": config["training_type"],
        "model_name": config.get("model_name"),
        "dataset": {"type": config.get("dataset_type")},
        "training_config": config.get("train_config", {}),
        "ray_config": {"num_workers": runtime.world_size},
        "grpo_rollout": config.get("grpo_rollout"),
        "async_eval": config.get("async_eval"),
    }
    return resolve_execution(job_view, facts, target=provisional.target), facts
