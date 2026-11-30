from liquid_finetune.checkpointing.model_loading import load_model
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
