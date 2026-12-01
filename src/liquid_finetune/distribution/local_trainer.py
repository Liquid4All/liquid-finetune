import torch
from accelerate.utils import set_seed

from liquid_finetune.checkpointing.callback import hydrate_missing_ray_metrics
from liquid_finetune.data_loading.dataset_loader import DatasetLoader
from liquid_finetune.data_loading.local_data import create_local_datasets
from liquid_finetune.distribution.distributed_configs import (
    strip_distributed_training_config,
)
from liquid_finetune.distribution.ray_runtime import normalize_visible_devices
from liquid_finetune.distribution.runtime import (
    TrainContext,
    build_worker_config,
    load_preprocessing_tokenizer,
    local_runtime,
    resolve_dataset_type,
    resolve_worker_plan,
)
from liquid_finetune.training import worker_main


def local_trainer(job_config: dict, execution_plan=None):
    """Run supported single-GPU trainers in the current process without Ray Train."""
    normalize_visible_devices()
    process_group_initialized_on_entry = torch.distributed.is_initialized()
    set_seed(42)
    train_config = strip_distributed_training_config(
        job_config["training_config"], num_workers=1
    )
    dataset_config = job_config["dataset"]
    dataset_type = resolve_dataset_type(job_config)
    tokenizer = load_preprocessing_tokenizer(job_config, train_config, dataset_type)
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
    loop_config = build_worker_config(job_config, train_config, dataset_type)
    print("\nTraining locally on 1 GPU without Ray Train")
    runtime = local_runtime()
    plan = resolve_worker_plan(
        job_config,
        train_config,
        world_size=1,
        execution_plan=execution_plan,
        runtime_info={
            "accelerator_family": (
                "rocm" if getattr(torch.version, "hip", None) else "cuda"
            ),
            "accelerator_count": 1,
            "supported_dtypes": ["float32", "float16", "bfloat16"],
            "features": {},
        },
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
