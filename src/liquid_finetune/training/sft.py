from transformers import Trainer, TrainingArguments
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

from liquid_finetune.checkpointing.callback import LiquidCheckpointCallback
from liquid_finetune.checkpointing.manual_sharded import (
    build_manual_sharded_export_metadata_from_config,
    save_manual_sharded_checkpoint,
    should_run_final_manual_sharded_save,
)
from liquid_finetune.data_loading.tokenize_data import create_vlm_collate_fn
from liquid_finetune.data_loading.vlm_batching import add_vlm_tile_counts
from liquid_finetune.quantization.qat import (
    finalize_qat_after_peft,
    prepare_model_for_qat,
)
from liquid_finetune.training.default_configs.sft_configs import SFT_EXCLUDED_KEYS
from liquid_finetune.training.moe_utils.ep_runtime import log_cuda_memory
from liquid_finetune.training.moe_utils.memory_trace import (
    init_memory_trace,
    write_memory_trace_event,
)
from liquid_finetune.training.moe_utils.metrics import MoEMetricsCallback
from liquid_finetune.training.model_runtime import (
    apply_model_parallelism,
    prepare_model_parallelism,
    resolve_model_runtime,
    synchronize_model_runtime,
)
from liquid_finetune.training.peft.peft import (
    configure_peft_model,
    merge_and_save_distributed_peft_model,
    merge_and_save_peft_model,
)
from liquid_finetune.training.objectives import is_vision_dataset
from liquid_finetune.training.utils.benchmarking import add_benchmark_callback
from liquid_finetune.training.utils.config_filter import (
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
    CausalLMLossTokenCountMixin,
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
    load_training_model,
    set_vlm_max_steps,
)


class LFMDataCollatorForLanguageModeling(DataCollatorForLanguageModeling):
    """TRL collator that applies masks produced by Liquid's tokenizer."""

    def torch_call(self, examples):
        masked_examples = []
        for example in examples:
            item = dict(example)
            masks = [
                item.pop(name)
                for name in ("assistant_masks", "completion_mask")
                if name in item
            ]
            if masks:
                input_ids = item["input_ids"]
                if any(len(mask) != len(input_ids) for mask in masks):
                    raise ValueError("SFT loss mask length must match input_ids")
                labels = list(item.get("labels", input_ids))
                item["labels"] = [
                    label if all(mask[index] for mask in masks) else -100
                    for index, label in enumerate(labels)
                ]
            masked_examples.append(item)
        return super().torch_call(masked_examples)


class LFMSFTTrainer(
    ModelFeatureTrainerMixin,
    VLMParameterParticipationMixin,
    ManualShardedCheckpointMixin,
    ShardedDataLoaderMixin,
    CausalLMLossTokenCountMixin,
    Trainer,
):
    """One SFT trainer with optional vision, MoE, and sharding features."""


def build_sft_data_collator(tokenizer, train_config: dict):
    padding_free = train_config.get("padding_free", train_config.get("packing", False))
    return LFMDataCollatorForLanguageModeling(
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        padding_free=padding_free,
    )


def train(context):
    return sft_run(
        context.config,
        context.train_dataset,
        context.eval_dataset,
        context.runtime.prepare_trainer,
        execution_plan=context.plan,
    )


def sft_run(
    training_config: dict,
    train_dataset,
    eval_dataset=None,
    prepare_trainer=lambda trainer: trainer,
    execution_plan=None,
):
    peft_config = training_config.get("peft_config")
    job_name = training_config.get("job_name", "liquid-ft-run")
    train_config = training_config.get("train_config", {})
    is_vlm = is_vision_dataset(training_config.get("dataset_type"))
    run_name_template = train_config.get("liquid_run_name_template")
    resume_from = train_config.get("resume_from_checkpoint")
    adapter_path = train_config.get("adapter_path")
    output_dir = train_config.get("output_dir", "")
    uses_peft = bool(peft_config or adapter_path)

    model, processor = load_training_model(
        training_config,
        train_config,
        is_vlm=is_vlm,
        enable_rocm_text_fa2=True,
    )

    model_runtime = resolve_model_runtime(
        model,
        train_config,
        uses_peft=uses_peft,
        execution_plan=execution_plan,
    )
    if model_runtime.is_moe:
        init_memory_trace(output_dir, framework="liquid")
        write_memory_trace_event("after_model_load", always=True)
        log_cuda_memory("after_load_model")

    excluded_keys = (
        SFT_EXCLUDED_KEYS
        | VLM_RUNTIME_EXCLUDED_KEYS
        | {
            "liquid_run_name_template",
            "model_config",
            "moe_training",
            "optimizer_type",
        }
    )
    if model_runtime.manual_sharded:
        excluded_keys |= {"deepspeed"}
    filtered, _ = filter_runtime_config_kwargs(
        train_config,
        excluded_keys=excluded_keys,
        config_cls=TrainingArguments,
    )
    if is_vlm:
        set_vlm_max_steps(
            filtered,
            train_dataset,
            default_batch_size=4,
            default_epochs=3,
        )
    default_eval_batch_size(filtered)

    tracker = init_tracking_from_config(
        job_name,
        train_config,
        output_dir=output_dir or None,
        resume_from_checkpoint=resume_from,
    )
    config_kwargs = {
        "report_to": tracker,
        "run_name": job_name,
        "remove_unused_columns": False,
        **filtered,
    }
    checkpoint_format = train_config.get("manual_sharded_checkpoint_format", "hf")
    if model_runtime.manual_sharded:
        validate_manual_sharded_training_args(
            config_kwargs, checkpoint_format=checkpoint_format
        )
    training_args = apply_runtime_training_args(
        TrainingArguments(**config_kwargs), train_config
    )

    prepare_model_for_qat(
        model,
        train_config,
        is_vlm=is_vlm,
        uses_peft=uses_peft,
        resume_from_checkpoint=resume_from,
    )
    model_runtime = prepare_model_parallelism(
        model_runtime,
        model,
        execution_plan=execution_plan,
    )

    model = configure_peft_model(
        model, peft_config=peft_config, adapter_path=adapter_path
    )
    if is_vlm and train_config.get("freeze_vision_encoder", False):
        freeze_vlm_modules(model, ["model.vision_tower"])
    finalize_qat_after_peft(model)
    model = apply_model_parallelism(model, model_runtime, train_config)

    group_by_tiles = bool(train_config.get("group_by_image_tiles", False))
    if is_vlm:
        if group_by_tiles:
            train_dataset = add_vlm_tile_counts(train_dataset, processor)
        collator = create_vlm_collate_fn(
            processor,
            assistant_only_loss=bool(train_config.get("assistant_only_loss", True)),
            max_length=train_config.get("max_length"),
        )
    else:
        collator = build_sft_data_collator(processor, train_config)

    lr_multipliers = resolve_vlm_lr_multipliers(train_config) if is_vlm else None
    export_metadata = build_manual_sharded_export_metadata_from_config(
        training_config, processing_class=processor
    )
    manual_sharded = model_runtime.manual_sharded
    trainer = LFMSFTTrainer(
        is_vlm=is_vlm,
        is_moe=model_runtime.is_moe,
        lr_multipliers=lr_multipliers,
        optimizer_type=train_config.get("optimizer_type", "adamw"),
        group_by_image_tiles=group_by_tiles,
        ep_config=model_runtime.ep_config,
        manual_sharded=manual_sharded,
        run_name_template=run_name_template,
        checkpoint_staging_dir=train_config.get("checkpoint_staging_dir"),
        manual_sharded_checkpoint_format=checkpoint_format,
        manual_sharded_export_metadata=export_metadata,
        model=model,
        processing_class=processor,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
    )
    if model_runtime.is_moe:
        trainer.callback_handler.callbacks.insert(0, MoEMetricsCallback())
    trainer.add_callback(
        LiquidCheckpointCallback(
            run_name_template=run_name_template,
            manual_sharded=manual_sharded,
        )
    )
    add_benchmark_callback(
        trainer,
        training_config,
        processor,
        is_vlm=is_vlm,
        output_dir=output_dir,
        direct=model_runtime.is_moe,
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
