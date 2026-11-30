import torch
from accelerate.utils import set_seed

from liquid_finetune.checkpointing.callback import hydrate_missing_ray_metrics
from liquid_finetune.checkpointing.model_loading import load_tokenizer
from liquid_finetune.data_loading.dataset_loader import DatasetLoader
from liquid_finetune.data_loading.local_data import create_local_datasets
from liquid_finetune.distribution.distributed_configs import (
    strip_distributed_training_config,
)
from liquid_finetune.distribution.plan import ExecutionPlan, resolve_execution
from liquid_finetune.distribution.ray_runtime import normalize_visible_devices
from liquid_finetune.distribution.runtime import TrainContext, local_runtime
from liquid_finetune.training import worker_main
from liquid_finetune.training.types import objective_name, pretokenizes_text

normalize_visible_devices()


def local_trainer(job_config: dict, execution_plan=None):
    """Run supported single-GPU trainers in the current process without Ray Train."""
    process_group_initialized_on_entry = torch.distributed.is_initialized()
    set_seed(42)
    training_type = job_config["training_type"]
    objective = objective_name(training_type)
    train_config = strip_distributed_training_config(
        job_config["training_config"], num_workers=1
    )
    dataset_config = job_config["dataset"]

    dataset_type = job_config.get("dataset_type")
    if isinstance(dataset_config, DatasetLoader):
        dataset_type = dataset_config.dataset_type
    elif dataset_type is None and training_type.startswith("vlm_"):
        dataset_type = training_type

    tokenizer = None
    if pretokenizes_text(training_type, dataset_type):
        tokenizer = load_tokenizer(
            job_config["model_name"],
            chat_template=train_config.get("chat_template"),
            chat_template_path=train_config.get("chat_template_path"),
            trust_remote_code=bool(train_config.get("trust_remote_code", False)),
        )
    if isinstance(dataset_config, DatasetLoader):
        train_dataset, eval_dataset = create_local_datasets(
            dataset_config,
            tokenizer=tokenizer,
            training_config=train_config,
        )
    elif isinstance(dataset_config, tuple):
        train_dataset, eval_dataset = dataset_config
    else:
        raise ValueError(f"Invalid dataset type: {type(dataset_config)}")
    loop_config = {
        "training_type": objective,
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
    print("\nTraining locally on 1 GPU without Ray Train")
    runtime = local_runtime()
    serialized_plan = job_config.get("_execution_plan")
    plan = (
        execution_plan
        or (ExecutionPlan.from_dict(serialized_plan) if serialized_plan else None)
        or resolve_execution(
            {**job_config, "training_config": train_config},
            {
                "accelerator_family": (
                    "rocm" if getattr(torch.version, "hip", None) else "cuda"
                ),
                "accelerator_count": 1,
                "supported_dtypes": ["float32", "float16", "bfloat16"],
                "features": {},
            },
        )
    )
    try:
        result = worker_main(
            TrainContext(
                config=loop_config,
                plan=plan,
                runtime=runtime,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
            )
        )
        return hydrate_missing_ray_metrics(result, train_config["output_dir"])
    finally:
        if (
            not process_group_initialized_on_entry
            and torch.distributed.is_initialized()
        ):
            torch.distributed.destroy_process_group()
