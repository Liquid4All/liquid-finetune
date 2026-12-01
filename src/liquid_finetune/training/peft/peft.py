import logging
import pathlib
import re
from datetime import datetime

from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer, PreTrainedModel, ProcessorMixin

from liquid_finetune.quantization.qat.metadata import (
    find_qat_config,
    write_qat_metadata,
)

logger = logging.getLogger(__name__)


def _merged_model_dir(
    output_dir: str, run_name_template: str | None = None
) -> pathlib.Path:
    output_path = pathlib.Path(output_dir)

    if run_name_template:
        merged_name = run_name_template.replace("-lora_a-", "-lora_m-")
        merged_name = re.sub(r"-e\d+(s\d+)?$", "", merged_name)
    else:
        merged_name = None
        if output_path.exists():
            for child in output_path.iterdir():
                if child.is_dir() and "-lora_a-" in child.name:
                    base = re.sub(r"-e\d+.*", "", child.name)
                    merged_name = base.replace("-lora_a-", "-lora_m-")
                    break

        if not merged_name:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            merged_name = f"merged_model-{timestamp}"

    return output_path / merged_name


def apply_peft_to_model(
    model: PreTrainedModel, peft_config: LoraConfig
) -> PreTrainedModel:
    logger.info("Applying fresh LoRA adapter")
    peft_model = get_peft_model(model, peft_config)
    peft_model.print_trainable_parameters()

    return peft_model


def load_peft_adapter(model: PreTrainedModel, adapter_path: str) -> PreTrainedModel:
    logger.info("Loading existing LoRA adapter from %s", adapter_path)
    adapter_dir = pathlib.Path(adapter_path).expanduser()
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter not found: {adapter_path}")

    peft_model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=True)
    peft_model.print_trainable_parameters()
    return peft_model


def configure_peft_model(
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


def merge_and_save_peft_model(
    model: PreTrainedModel,
    tokenizer_or_processor: AutoTokenizer | ProcessorMixin,
    output_dir: str,
    run_name_template: str | None = None,
) -> None:
    peft_model_dir = _merged_model_dir(output_dir, run_name_template)
    peft_model_dir.mkdir(parents=True, exist_ok=True)

    print(f"Merging and saving PEFT model to {peft_model_dir}")

    qat_config = find_qat_config(model)
    model = model.merge_and_unload()
    model.save_pretrained(str(peft_model_dir))
    tokenizer_or_processor.save_pretrained(str(peft_model_dir))
    if qat_config is not None:
        write_qat_metadata(peft_model_dir, qat_config)


def merge_and_save_distributed_peft_model(
    model: PreTrainedModel,
    trainer,
    output_dir: str,
    run_name_template: str | None = None,
) -> None:
    from liquid_finetune.checkpointing.manual_sharded import (
        save_manual_sharded_model_export,
    )

    peft_model_dir = _merged_model_dir(output_dir, run_name_template)
    logger.info("Merging distributed PEFT model for export to %s", peft_model_dir)
    qat_config = find_qat_config(model)
    model = model.merge_and_unload()
    save_manual_sharded_model_export(
        model=model,
        accelerator=trainer.accelerator,
        output_dir=str(peft_model_dir),
        processing_class=trainer.processing_class,
        data_collator=trainer.data_collator,
        training_args=trainer.args,
        ep_group=(
            trainer.ep_config["ep_group"] if trainer.ep_config is not None else None
        ),
        checkpoint_staging_dir=getattr(trainer, "checkpoint_staging_dir", None),
        export_metadata=trainer.get_manual_sharded_export_metadata(),
    )
    if trainer.is_world_process_zero() and qat_config is not None:
        write_qat_metadata(peft_model_dir, qat_config)
