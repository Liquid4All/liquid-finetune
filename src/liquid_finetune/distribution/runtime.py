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
from liquid_finetune.training.objectives import objective_name, pretokenizes_text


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


def resolve_dataset_type(job_config: dict[str, Any]) -> str | None:
    dataset_type = job_config.get("dataset_type")
    dataset = job_config.get("dataset")
    if getattr(dataset, "dataset_type", None) is not None:
        return dataset.dataset_type
    if dataset_type is None and job_config["training_type"].startswith("vlm_"):
        return job_config["training_type"]
    return dataset_type


def load_preprocessing_tokenizer(
    job_config: dict[str, Any], train_config: dict, dataset_type: str | None
):
    if not pretokenizes_text(job_config["training_type"], dataset_type):
        return None

    from liquid_finetune.checkpointing.model_loading import load_tokenizer

    return load_tokenizer(
        job_config["model_name"],
        chat_template=train_config.get("chat_template"),
        chat_template_path=train_config.get("chat_template_path"),
        trust_remote_code=bool(train_config.get("trust_remote_code", False)),
    )


def build_worker_config(
    job_config: dict[str, Any], train_config: dict, dataset_type: str | None
) -> dict[str, Any]:
    return {
        "training_type": objective_name(job_config["training_type"]),
        "dataset_type": dataset_type,
        "model_name": job_config["model_name"],
        "job_name": job_config.get("job_name", "liquid-ft-run"),
        "train_config": train_config,
        "peft_config": job_config.get("peft_config"),
        "model_config": job_config.get("model_config"),
        "benchmark_configs": job_config.get("benchmark_configs"),
        "rewards": job_config.get("rewards"),
        "rl_env": job_config.get("rl_env"),
        "grpo_rollout": job_config.get("grpo_rollout"),
        "async_eval": job_config.get("async_eval"),
        "config_dir": job_config.get("config_dir"),
    }


def resolve_worker_plan(
    job_config: dict[str, Any],
    train_config: dict,
    *,
    world_size: int,
    execution_plan: ExecutionPlan | None = None,
    runtime_info: dict[str, Any] | None = None,
) -> ExecutionPlan:
    serialized = job_config.get("_execution_plan")
    plan = execution_plan or (
        ExecutionPlan.from_dict(serialized) if serialized else None
    )
    if plan is not None and plan.world_size == world_size:
        return plan

    config = {
        **job_config,
        "training_config": train_config,
        "ray_config": {
            **(job_config.get("ray_config") or {}),
            "num_workers": world_size,
        },
    }
    return resolve_execution(
        config,
        runtime_info,
        target=plan.target if plan is not None else None,
    )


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
