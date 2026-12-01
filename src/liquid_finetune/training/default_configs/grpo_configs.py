from liquid_finetune import GRPO_OUTPUT_PATH
from liquid_finetune.distribution.distributed_configs import DEEPSPEED_ZERO2_CONFIG
from liquid_finetune.training.utils.config_filter import (
    BASE_RUNTIME_EXCLUDED_KEYS,
    MODEL_RUNTIME_EXCLUDED_KEYS,
)

# === GRPO config hygiene ===
#
# This module is auto-discovered by training/default_configs/__init__.py. Any new
# DEFAULT_* / MOE_* dict becomes available via `extends:` in YAML.
#
# Field names match TRL v1.0 GRPOConfig. Keys not recognized by GRPOConfig must
# be added to GRPO_EXCLUDED_KEYS so the training loop strips them before
# construction.

# The unified GRPO loop consumes these before building GRPOConfig(**filtered).
GRPO_EXCLUDED_KEYS = BASE_RUNTIME_EXCLUDED_KEYS | MODEL_RUNTIME_EXCLUDED_KEYS

########################
#     GRPO CONFIGS     #
########################


DEFAULT_GRPO = {
    "output_dir": GRPO_OUTPUT_PATH,
    # --- Core training schedule ---
    "num_train_epochs": 1,
    "per_device_train_batch_size": 8,
    "gradient_accumulation_steps": 1,
    "learning_rate": 1e-6,
    "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.03,
    "max_grad_norm": 1.0,
    "logging_steps": 10,
    "logging_first_step": True,
    "save_strategy": "steps",
    "save_steps": 200,
    "eval_strategy": "no",
    "bf16": True,
    "gradient_checkpointing": True,
    "ddp_find_unused_parameters": False,
    # --- GRPO algorithmic ---
    "num_generations": 8,
    "max_completion_length": 256,
    "beta": 0.0,  # KL off; TRL v1 default, ref model not loaded
    "epsilon": 0.2,
    "loss_type": "dapo",  # TRL v1 default
    "scale_rewards": "group",
    "mask_truncated_completions": True,  # DAPO recommendation
    "log_completions": True,
    "num_completions_to_print": 4,
    # --- vLLM rollouts (colocate by default; single-node friendly) ---
    "use_vllm": True,
    "vllm_mode": "colocate",
    "vllm_gpu_memory_utilization": 0.3,
    "vllm_enable_sleep_mode": True,
    "vllm_importance_sampling_correction": True,  # TRL v1 default; keep
    # --- DeepSpeed ZeRO-2 backend ---
    "deepspeed": DEEPSPEED_ZERO2_CONFIG,
}


DEFAULT_VLM_GRPO = {
    **DEFAULT_GRPO,
    # VLM-specific: consumed by the shared model-feature trainer.
    "min_image_tokens": None,
    "max_image_tokens": None,
    "do_image_splitting": True,
    "lr_multipliers": {
        "model.vision_tower": 0.1,
        "model.multi_modal_projector": 1.0,
        "model.language_model": 1.0,
    },
    # VLMs are memory-heavy: smaller batch, more accumulation, smaller groups
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "num_generations": 4,
    "vllm_gpu_memory_utilization": 0.25,
    "remove_unused_columns": False,  # preserve image inputs
    # Mixed text/image ranks execute different parameter graphs. DDP can track
    # those unused vision parameters; ZeRO-2 builds mismatched reduction buckets.
    "deepspeed": None,
    "ddp_find_unused_parameters": True,
    # TRL <=1.17 conditionally gathers images only on ranks whose local batch
    # has images, deadlocking distributed mixed text/image training (#8177).
    "log_multimodal": False,
}
