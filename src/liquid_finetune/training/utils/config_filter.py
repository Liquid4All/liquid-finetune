from __future__ import annotations

import inspect
import logging
from typing import Any

logger = logging.getLogger(__name__)

BASE_RUNTIME_EXCLUDED_KEYS = {
    "training_type",
    "wandb_logging",
    "tracker",
    "trackio_space_id",
    "resume_from_checkpoint",
    "liquid_run_name_template",
}

MODEL_RUNTIME_EXCLUDED_KEYS = {
    "model_config",
    "chat_template",
    "chat_template_path",
    "trust_remote_code",
    "adapter_path",
    "qat",
}

DISTRIBUTED_RUNTIME_EXCLUDED_KEYS = {
    "reshard_after_forward",
    "fsdp_cpu_offload",
}

MANUAL_SHARDED_RUNTIME_EXCLUDED_KEYS = {
    "checkpoint_staging_dir",
    "manual_sharded_checkpoint_format",
}

VLM_RUNTIME_EXCLUDED_KEYS = {
    "min_image_tokens",
    "max_image_tokens",
    "do_image_splitting",
    "group_by_image_tiles",
    "lr_multipliers",
    "vision_encoder_lr_multiplier",
    "freeze_vision_encoder",
}

RUNTIME_TRAINING_ARGUMENTS = frozenset({"group_by_length"})


def filter_runtime_config_kwargs(
    config: dict[str, Any],
    *,
    excluded_keys: set[str],
    config_cls: type | None = None,
) -> tuple[dict[str, Any], list[str]]:
    filtered = {k: v for k, v in config.items() if k not in excluded_keys}
    if config_cls is None:
        return filtered, []

    valid_keys = set(inspect.signature(config_cls.__init__).parameters) - {"self"}
    # Transformers 5 folded ``warmup_ratio`` into the float-valued
    # ``warmup_steps`` argument: values below 1 are interpreted as a ratio.
    # Preserve existing LEAP configs (and user overrides) across that rename.
    if (
        "warmup_ratio" in filtered
        and "warmup_ratio" not in valid_keys
        and "warmup_steps" in valid_keys
    ):
        filtered.setdefault("warmup_steps", filtered["warmup_ratio"])
        filtered.pop("warmup_ratio")
    dropped = sorted(
        k
        for k in filtered
        if k not in valid_keys and k not in RUNTIME_TRAINING_ARGUMENTS
    )
    if dropped:
        logger.warning(
            "Dropping unrecognized %s config keys (possible typo): %s",
            config_cls.__name__,
            dropped,
        )
    return {k: v for k, v in filtered.items() if k in valid_keys}, dropped


def apply_runtime_training_args(args, config: dict[str, Any]):
    """Attach LFT-owned Trainer options removed from upstream argument classes."""
    for key in RUNTIME_TRAINING_ARGUMENTS:
        if key in config:
            setattr(args, key, config[key])
    return args
