from __future__ import annotations

import logging

from peft import LoraConfig
from transformers import PreTrainedModel
from trl import GRPOConfig, GRPOTrainer

from liquid_finetune.checkpointing.callback import LiquidCheckpointCallback
from liquid_finetune.checkpointing.model_loading import (
    is_moe_model,
    load_model,
    load_vlm_model,
)
from liquid_finetune.quantization.qat import (
    finalize_qat_after_peft,
    prepare_model_for_qat,
)
from liquid_finetune.quantization.qat.grpo import QATGRPOReferenceMixin
from liquid_finetune.rl.rewards import resolve_reward_specs
from liquid_finetune.training.default_configs.grpo_configs import (
    GRPO_EXCLUDED_KEYS,
)
from liquid_finetune.training.peft.peft import (
    apply_peft_to_model,
    load_peft_adapter,
    merge_and_save_peft_model,
)
from liquid_finetune.training.types import is_vision_dataset
from liquid_finetune.training.utils.benchmarking import add_benchmark_callback
from liquid_finetune.training.utils.config_filter import (
    VLM_RUNTIME_EXCLUDED_KEYS,
    filter_runtime_config_kwargs,
)
from liquid_finetune.training.utils.generation_config import (
    apply_model_generation_defaults,
)
from liquid_finetune.training.utils.logging import (
    finish_tracker,
    is_rank_zero,
)
from liquid_finetune.training.utils.trainer_lifecycle import run_training_safely
from liquid_finetune.training.utils.trainer_mixins import ModelFeatureTrainerMixin
from liquid_finetune.training.utils.vlm_grpo import VLMGRPOFeatureMixin
from liquid_finetune.training.utils.vlm_optimizer import resolve_vlm_lr_multipliers
from liquid_finetune.training.utils.worker_setup import init_tracking_from_config

logger = logging.getLogger(__name__)


class LFMGRPOTrainer(
    VLMGRPOFeatureMixin,
    ModelFeatureTrainerMixin,
    QATGRPOReferenceMixin,
    GRPOTrainer,
):
    """One GRPO trainer with optional vision behavior."""


def _apply_grpo_peft(
    model: PreTrainedModel,
    *,
    peft_config: LoraConfig | None,
    adapter_path: str | None,
) -> PreTrainedModel:
    if adapter_path:
        return load_peft_adapter(model, adapter_path)
    if peft_config:
        return apply_peft_to_model(model, peft_config)
    return model


def train(context):
    return grpo_run(
        context.config,
        context.train_dataset,
        context.eval_dataset,
        context.runtime.prepare_trainer,
    )


def grpo_run(
    training_config: dict,
    train_dataset,
    eval_dataset=None,
    prepare_trainer=lambda trainer: trainer,
):
    peft_config = training_config.get("peft_config")
    model_name = training_config.get("model_name", "")
    job_name = training_config.get("job_name", "liquid-ft-run")
    train_config = training_config.get("train_config", {})
    is_vlm = is_vision_dataset(training_config.get("dataset_type"))
    qat_config = train_config.get("qat")
    adapter_path = train_config.get("adapter_path")
    uses_peft = bool(peft_config or adapter_path)
    if qat_config and train_config.get("use_vllm", False):
        raise ValueError(
            "QAT GRPO requires use_vllm: false so rollout and training use "
            "the same fake-quantized model."
        )

    run_name_template = train_config.get("liquid_run_name_template")
    resume_from = train_config.get("resume_from_checkpoint")
    output_dir = train_config.get("output_dir", "")
    filtered, _ = filter_runtime_config_kwargs(
        train_config,
        excluded_keys=GRPO_EXCLUDED_KEYS | VLM_RUNTIME_EXCLUDED_KEYS,
        config_cls=GRPOConfig,
    )
    tracker = init_tracking_from_config(
        job_name,
        train_config,
        output_dir=output_dir or None,
        resume_from_checkpoint=resume_from,
    )
    training_args = GRPOConfig(
        report_to=tracker,
        run_name=job_name,
        **filtered,
    )

    if is_vlm:
        model, processor = load_vlm_model(
            model_name,
            min_image_tokens=train_config.get("min_image_tokens"),
            max_image_tokens=train_config.get("max_image_tokens"),
            do_image_splitting=train_config.get("do_image_splitting", True),
        )
    else:
        model, processor = load_model(
            model_name,
            model_config=training_config.get("model_config"),
            chat_template=train_config.get("chat_template"),
            chat_template_path=train_config.get("chat_template_path"),
            trust_remote_code=bool(train_config.get("trust_remote_code", False)),
        )
    if is_moe_model(model):
        raise ValueError("GRPO for MoE models is not supported yet")

    apply_model_generation_defaults(training_args, model, filtered)
    prepare_model_for_qat(
        model,
        train_config,
        is_vlm=is_vlm,
        uses_peft=uses_peft,
        resume_from_checkpoint=resume_from,
    )
    tokenizer = processor.tokenizer if is_vlm else processor
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = _apply_grpo_peft(
        model,
        peft_config=peft_config,
        adapter_path=adapter_path,
    )
    finalize_qat_after_peft(model)

    reward_funcs, reward_weights = resolve_reward_specs(
        training_config.get("rewards"),
        training_config.get("config_dir") or ".",
    )
    rollout_func = _build_environment_rollout(
        training_config.get("rl_env"), reward_funcs, reward_weights
    )
    if rollout_func is not None:
        rollout_func, reward_funcs, reward_weights = rollout_func
    if not reward_funcs:
        raise ValueError(
            "GRPO requires at least one reward function. Add a `rewards:` block "
            "or set `rl_env:` to use an OpenEnv environment reward."
        )
    if reward_weights is not None:
        training_args.reward_weights = reward_weights

    trainer = LFMGRPOTrainer(
        is_vlm=is_vlm,
        is_moe=False,
        lr_multipliers=(resolve_vlm_lr_multipliers(train_config) if is_vlm else None),
        qat_config=qat_config,
        model=model,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processor,
        rollout_func=rollout_func,
    )
    trainer.add_callback(LiquidCheckpointCallback(run_name_template=run_name_template))
    add_benchmark_callback(
        trainer,
        training_config,
        processor,
        is_vlm=is_vlm,
        output_dir=output_dir,
    )
    trainer = prepare_trainer(trainer)
    result = run_training_safely(trainer, resume_from_checkpoint=resume_from)

    if uses_peft and is_rank_zero():
        merge_and_save_peft_model(
            model, processor, training_args.output_dir, run_name_template
        )
    finish_tracker(tracker)
    return result


def _build_environment_rollout(rl_env_cfg, reward_funcs, reward_weights):
    if rl_env_cfg is None:
        return None
    try:
        from liquid_finetune.rl.environments import (
            build_openenv_rollout_func,
            connect_openenv,
            env_reward,
        )
    except ImportError as exc:
        raise ImportError(
            "`rl_env:` requires the optional OpenEnv extra. "
            "Install with: uv sync --extra rl-env"
        ) from exc

    client = connect_openenv(rl_env_cfg)
    rollout_func = build_openenv_rollout_func(
        client,
        max_turns=int(rl_env_cfg.get("max_turns", 1)),
        reset_kwargs=rl_env_cfg.get("reset_kwargs") or {},
        action_key=rl_env_cfg.get("action_key", "message"),
    )
    reward_funcs = [env_reward, *reward_funcs]
    if reward_weights is not None:
        reward_weights = [1.0, *reward_weights]
    return rollout_func, reward_funcs, reward_weights
