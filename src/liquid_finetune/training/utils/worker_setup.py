import math

from liquid_finetune.checkpointing.model_loading import load_model, load_vlm_model
from liquid_finetune.training.utils.logging import init_tracker


def init_tracking_from_config(
    job_name: str,
    train_config: dict,
    *,
    output_dir: str | None = None,
    resume_from_checkpoint: str | None = None,
) -> str:
    """Initialize configured tracking and return the normalized tracker name."""
    tracker = train_config.get("tracker", "none")
    if tracker == "none" and train_config.get("wandb_logging", False):
        tracker = "wandb"

    init_tracker(
        job_name,
        tracker,
        train_config.get("trackio_space_id"),
        output_dir=output_dir,
        resume_from_checkpoint=resume_from_checkpoint,
    )
    return tracker


def default_eval_batch_size(train_config_filtered: dict) -> None:
    """Default eval batch size to train batch size when unspecified."""
    if "per_device_eval_batch_size" not in train_config_filtered:
        train_config_filtered["per_device_eval_batch_size"] = train_config_filtered.get(
            "per_device_train_batch_size", 1
        )


def load_causal_lm_for_training(
    training_config: dict,
    *,
    model_name: str,
    train_config: dict,
    **load_kwargs,
):
    """Load a causal LM with the repo-standard config/template overrides."""
    return load_model(
        model_name,
        model_config=training_config.get("model_config"),
        chat_template=train_config.get("chat_template"),
        chat_template_path=train_config.get("chat_template_path"),
        trust_remote_code=bool(train_config.get("trust_remote_code", False)),
        **load_kwargs,
    )


def load_training_model(
    training_config: dict,
    train_config: dict,
    *,
    is_vlm: bool,
    enable_rocm_text_fa2: bool = False,
):
    model_name = training_config.get("model_name", "")
    if not is_vlm:
        return load_causal_lm_for_training(
            training_config,
            model_name=model_name,
            train_config=train_config,
        )
    return load_vlm_model(
        model_name,
        min_image_tokens=train_config.get("min_image_tokens"),
        max_image_tokens=train_config.get("max_image_tokens"),
        do_image_splitting=train_config.get("do_image_splitting", True),
        enable_rocm_text_fa2=enable_rocm_text_fa2,
    )


def set_vlm_max_steps(
    filtered: dict,
    train_dataset,
    *,
    default_batch_size: int,
    default_epochs: int,
) -> None:
    batch_size = filtered.get("per_device_train_batch_size", default_batch_size)
    accumulation = filtered.get("gradient_accumulation_steps", 1)
    epochs = filtered.pop("num_train_epochs", default_epochs)
    max_steps = filtered.get("max_steps")
    if max_steps is None or max_steps < 1:
        steps_per_epoch = math.ceil(len(train_dataset) / batch_size)
        filtered["max_steps"] = max(1, int(steps_per_epoch * epochs // accumulation))
    else:
        filtered["max_steps"] = int(max_steps)
    if not filtered.get("dataloader_num_workers", 0):
        filtered.pop("dataloader_prefetch_factor", None)
