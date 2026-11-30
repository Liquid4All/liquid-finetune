import logging
import math
from typing import cast

from transformers import PreTrainedTokenizerBase, ProcessorMixin
from trl import DPOConfig, DPOTrainer

from liquid_finetune.checkpointing.callback import LiquidCheckpointCallback
from liquid_finetune.checkpointing.manual_sharded import (
    build_manual_sharded_export_metadata_from_config,
    save_manual_sharded_checkpoint,
    should_run_final_manual_sharded_save,
)
from liquid_finetune.checkpointing.model_loading import load_vlm_model
from liquid_finetune.data_loading.vlm_batching import add_vlm_tile_counts
from liquid_finetune.data_loading.vlm_collators import (
    PathLoadingVisionPreferenceCollator,
)
from liquid_finetune.quantization.qat import (
    finalize_qat_after_peft,
    prepare_dpo_reference_model,
    prepare_model_for_qat,
)
from liquid_finetune.training.moe_utils.metrics import MoEMetricsCallback
from liquid_finetune.training.model_runtime import (
    apply_model_parallelism,
    prepare_model_parallelism,
    resolve_model_runtime,
    synchronize_model_runtime,
)
from liquid_finetune.training.peft.peft import (
    apply_peft_to_model,
    load_peft_adapter,
    merge_and_save_distributed_peft_model,
    merge_and_save_peft_model,
)
from liquid_finetune.training.types import is_vision_dataset
from liquid_finetune.training.utils.benchmarking import add_benchmark_callback
from liquid_finetune.training.utils.config_filter import (
    BASE_RUNTIME_EXCLUDED_KEYS,
    DISTRIBUTED_RUNTIME_EXCLUDED_KEYS,
    MANUAL_SHARDED_RUNTIME_EXCLUDED_KEYS,
    MODEL_RUNTIME_EXCLUDED_KEYS,
    VLM_RUNTIME_EXCLUDED_KEYS,
    apply_runtime_training_args,
    filter_runtime_config_kwargs,
)
from liquid_finetune.training.utils.logging import (
    finish_tracker,
    is_rank_zero,
)
from liquid_finetune.training.utils.trainer_lifecycle import run_training_safely
from liquid_finetune.training.utils.trainer_mixins import (
    ManualShardedCheckpointMixin,
    ModelFeatureTrainerMixin,
    ShardedDataLoaderMixin,
    validate_manual_sharded_training_args,
)
from liquid_finetune.training.utils.vlm_optimizer import (
    freeze_vlm_modules,
    resolve_vlm_lr_multipliers,
)
from liquid_finetune.training.utils.vlm_parameter_participation import (
    VLMParameterParticipationMixin,
)
from liquid_finetune.training.utils.worker_setup import (
    default_eval_batch_size,
    init_tracking_from_config,
    load_causal_lm_for_training,
)

logger = logging.getLogger(__name__)


class LFMDPOTrainer(
    ModelFeatureTrainerMixin,
    VLMParameterParticipationMixin,
    ManualShardedCheckpointMixin,
    ShardedDataLoaderMixin,
    DPOTrainer,
):
    """One DPO trainer with optional vision, MoE, and sharding features."""

    def _prepare_dataset(self, dataset, *args, **kwargs):
        return dataset

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)


def train(context):
    return dpo_run(
        context.config,
        context.train_dataset,
        context.eval_dataset,
        context.runtime.prepare_trainer,
        execution_plan=context.plan,
    )


def dpo_run(
    training_config: dict,
    train_dataset,
    eval_dataset=None,
    prepare_trainer=lambda trainer: trainer,
    execution_plan=None,
):
    peft_config = training_config.get("peft_config")
    model_name = training_config.get("model_name", "")
    job_name = training_config.get("job_name", "liquid-ft-run")
    train_config = training_config.get("train_config", {})
    is_vlm = is_vision_dataset(training_config.get("dataset_type"))
    run_name_template = train_config.get("liquid_run_name_template")
    resume_from = train_config.get("resume_from_checkpoint")
    adapter_path = train_config.get("adapter_path")
    output_dir = train_config.get("output_dir", "")
    uses_peft = bool(peft_config or adapter_path)

    def load_policy():
        return _load_policy(training_config, model_name, train_config, is_vlm=is_vlm)

    model, processor = load_policy()
    model_runtime = resolve_model_runtime(
        model,
        train_config,
        uses_peft=uses_peft,
        execution_plan=execution_plan,
    )

    excluded_keys = (
        BASE_RUNTIME_EXCLUDED_KEYS
        | MODEL_RUNTIME_EXCLUDED_KEYS
        | DISTRIBUTED_RUNTIME_EXCLUDED_KEYS
        | MANUAL_SHARDED_RUNTIME_EXCLUDED_KEYS
        | VLM_RUNTIME_EXCLUDED_KEYS
        | {"moe_training", "freeze_vision_encoder", "optimizer_type"}
    )
    if model_runtime.manual_sharded:
        excluded_keys |= {"deepspeed"}
    filtered, unsupported = filter_runtime_config_kwargs(
        train_config,
        excluded_keys=excluded_keys,
        config_cls=DPOConfig,
    )
    if model_runtime.is_moe:
        filtered["router_aux_loss_coef"] = 0.0
    if is_vlm and filtered.get("precompute_ref_log_probs"):
        logger.info("Disabling precompute_ref_log_probs for VLM DPO")
        filtered["precompute_ref_log_probs"] = False
    if is_vlm:
        _set_vlm_max_steps(filtered, train_dataset)
    default_eval_batch_size(filtered)
    if unsupported:
        logger.info("Dropping unsupported DPOConfig keys: %s", unsupported)

    tracker = init_tracking_from_config(
        job_name,
        train_config,
        output_dir=output_dir or None,
        resume_from_checkpoint=resume_from,
    )
    config_kwargs = {"report_to": tracker, "run_name": job_name, **filtered}
    checkpoint_format = train_config.get("manual_sharded_checkpoint_format", "hf")
    if model_runtime.manual_sharded:
        validate_manual_sharded_training_args(
            config_kwargs, checkpoint_format=checkpoint_format
        )
    training_args = apply_runtime_training_args(
        DPOConfig(**config_kwargs), train_config
    )

    prepare_model_for_qat(
        model,
        train_config,
        is_vlm=is_vlm,
        uses_peft=uses_peft,
        resume_from_checkpoint=resume_from,
    )
    ref_model = prepare_dpo_reference_model(
        train_config,
        policy_uses_peft=uses_peft and not model_runtime.manual_sharded,
        load_model=lambda: load_policy()[0],
        is_vlm=is_vlm,
    )
    model_runtime = prepare_model_parallelism(
        model_runtime,
        model,
        reference_model=ref_model,
        execution_plan=execution_plan,
    )

    if adapter_path:
        model = load_peft_adapter(model, adapter_path)
    elif peft_config:
        model = apply_peft_to_model(model, peft_config)
    finalize_qat_after_peft(model)
    if is_vlm and train_config.get("freeze_vision_encoder", False):
        freeze_vlm_modules(model, ["model.vision_tower"])
    model = apply_model_parallelism(model, model_runtime, train_config)
    if not hasattr(model, "warnings_issued"):
        model.warnings_issued = {}

    group_by_tiles = bool(train_config.get("group_by_image_tiles", False))
    collator = None
    if is_vlm:
        if group_by_tiles:
            train_dataset = add_vlm_tile_counts(train_dataset, processor)
        if not isinstance(processor, ProcessorMixin):
            raise TypeError("VLM DPO requires an AutoProcessor-compatible processor")
        collator = PathLoadingVisionPreferenceCollator(
            processor=processor,
            max_length=training_args.max_length,
            pad_to_multiple_of=training_args.pad_to_multiple_of,
        )

    manual_sharded = model_runtime.manual_sharded
    export_metadata = build_manual_sharded_export_metadata_from_config(
        training_config, processing_class=processor
    )
    trainer = LFMDPOTrainer(
        is_vlm=is_vlm,
        is_moe=model_runtime.is_moe,
        lr_multipliers=(resolve_vlm_lr_multipliers(train_config) if is_vlm else None),
        optimizer_type=train_config.get("optimizer_type", "adamw"),
        group_by_image_tiles=group_by_tiles,
        ep_config=model_runtime.ep_config,
        replicate_ep_batch=model_runtime.is_moe,
        manual_sharded=manual_sharded,
        run_name_template=run_name_template,
        checkpoint_staging_dir=train_config.get("checkpoint_staging_dir"),
        manual_sharded_checkpoint_format=checkpoint_format,
        manual_sharded_export_metadata=export_metadata,
        model=model,
        ref_model=ref_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=(
            processor if is_vlm else cast(PreTrainedTokenizerBase, processor)
        ),
        data_collator=collator,
    )
    trainer.add_callback(
        LiquidCheckpointCallback(
            run_name_template=run_name_template,
            manual_sharded=manual_sharded,
        )
    )
    if model_runtime.is_moe:
        trainer.add_callback(MoEMetricsCallback())
    add_benchmark_callback(
        trainer,
        training_config,
        processor,
        is_vlm=is_vlm,
        output_dir=output_dir,
        direct=model_runtime.is_moe or is_vlm,
    )
    trainer = prepare_trainer(trainer)
    synchronize_model_runtime(model_runtime)
    result = run_training_safely(trainer, resume_from_checkpoint=resume_from)

    if manual_sharded and should_run_final_manual_sharded_save(
        trainer=trainer,
        requested_save_strategy=filtered.get("save_strategy", "no"),
    ):
        save_manual_sharded_checkpoint(
            trainer=trainer,
            model=trainer.model,
            trial=None,
            checkpoint_format=checkpoint_format,
            ep_group=(
                model_runtime.ep_config["ep_group"]
                if model_runtime.ep_config is not None
                else None
            ),
            export_metadata=trainer.get_manual_sharded_export_metadata(),
        )

    if uses_peft:
        if manual_sharded:
            merge_and_save_distributed_peft_model(
                model, trainer, training_args.output_dir, run_name_template
            )
        elif is_rank_zero():
            merge_and_save_peft_model(
                model, processor, training_args.output_dir, run_name_template
            )
    finish_tracker(tracker)
    return result


def _load_policy(training_config, model_name, train_config, *, is_vlm: bool):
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
    )


def _set_vlm_max_steps(filtered: dict, train_dataset) -> None:
    batch_size = filtered.get("per_device_train_batch_size", 1)
    accumulation = filtered.get("gradient_accumulation_steps", 1)
    epochs = filtered.pop("num_train_epochs", 1)
    max_steps = filtered.get("max_steps")
    if max_steps is None or max_steps < 1:
        steps_per_epoch = math.ceil(len(train_dataset) / batch_size)
        filtered["max_steps"] = max(1, int(steps_per_epoch * epochs // accumulation))
    else:
        filtered["max_steps"] = int(max_steps)
    if not filtered.get("dataloader_num_workers", 0):
        filtered.pop("dataloader_prefetch_factor", None)
