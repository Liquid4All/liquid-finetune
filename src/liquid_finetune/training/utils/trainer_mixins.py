import logging

import torch
from torch.utils.data import DataLoader

from liquid_finetune.data_loading.length_grouping import (
    get_length_grouped_sampler,
    get_tile_count_grouped_sampler,
)
from liquid_finetune.checkpointing.manual_sharded import (
    finalize_manual_sharded_export_metadata,
    load_manual_sharded_model_checkpoint,
    load_manual_sharded_optimizer_checkpoint,
    MANUAL_SHARDED_CHECKPOINT_FORMATS,
    normalize_manual_sharded_checkpoint_format,
    save_manual_sharded_checkpoint,
    save_manual_sharded_model_export,
)

logger = logging.getLogger(__name__)


class ModelFeatureTrainerMixin:
    """Small Trainer seam for model features that affect the training runtime."""

    def __init__(
        self,
        *,
        is_vlm: bool = False,
        is_moe: bool = False,
        lr_multipliers: dict[str, float] | None = None,
        optimizer_type: str = "adamw",
        group_by_image_tiles: bool = False,
        ep_config: dict | None = None,
        replicate_ep_batch: bool = False,
        manual_sharded: bool = False,
        run_name_template: str | None = None,
        checkpoint_staging_dir: str | None = None,
        manual_sharded_checkpoint_format: str = "hf",
        manual_sharded_export_metadata: dict | None = None,
        **kwargs,
    ):
        self.is_vlm = is_vlm
        self.is_moe = is_moe
        self.vlm_parameter_participation = is_vlm
        self.lr_multipliers = lr_multipliers or {}
        self.optimizer_type = optimizer_type
        self.group_by_image_tiles = group_by_image_tiles
        self.ep_config = ep_config
        self.replicate_ep_batch = replicate_ep_batch
        self.manual_sharded = manual_sharded
        self.run_name_template = run_name_template
        self.checkpoint_staging_dir = checkpoint_staging_dir
        self.manual_sharded_checkpoint_format = manual_sharded_checkpoint_format
        self.manual_sharded_export_metadata = dict(manual_sharded_export_metadata or {})
        self._optimizer_group_names: list[str] = []
        super().__init__(**kwargs)

    def create_optimizer(self):
        if self.optimizer is not None:
            return self._maybe_trace_optimizer(self.optimizer)

        if self.is_vlm:
            from liquid_finetune.training.utils.vlm_optimizer import (
                build_vlm_param_groups,
                create_vlm_optimizer,
            )

            groups, self._optimizer_group_names = build_vlm_param_groups(
                self.model,
                self.lr_multipliers,
                base_lr=self.args.learning_rate,
                weight_decay=float(self.args.weight_decay),
            )
            self.optimizer = create_vlm_optimizer(
                groups,
                optimizer_type=self.optimizer_type,
                betas=(self.args.adam_beta1, self.args.adam_beta2),
            )
        elif self.is_moe:
            self.optimizer = torch.optim.AdamW(
                (
                    parameter
                    for parameter in self.model.parameters()
                    if parameter.requires_grad
                ),
                lr=self.args.learning_rate,
                weight_decay=self.args.weight_decay,
                betas=(self.args.adam_beta1, self.args.adam_beta2),
                fused=torch.cuda.is_available(),
            )
        else:
            self.optimizer = super().create_optimizer()
        return self._maybe_trace_optimizer(self.optimizer)

    def _maybe_trace_optimizer(self, optimizer):
        if not self.is_moe:
            return optimizer
        from liquid_finetune.training.moe_utils.memory_trace import wrap_optimizer_step

        return wrap_optimizer_step(optimizer, self._memory_trace_step)

    def _memory_trace_step(self) -> int:
        return int(getattr(getattr(self, "state", None), "global_step", 0))

    def compute_loss(self, model, inputs, *args, **kwargs):
        result = super().compute_loss(model, inputs, *args, **kwargs)
        if self.is_moe:
            from liquid_finetune.training.moe_utils.memory_trace import (
                write_memory_trace_event,
            )

            write_memory_trace_event(
                "after_forward_loss", step=self._memory_trace_step()
            )
        return result

    def training_step(self, model, inputs, *args, **kwargs):
        if self.ep_config is not None and self.replicate_ep_batch:
            from liquid_finetune.training.moe_utils.parallel import (
                replicate_batch_across_ep,
            )

            inputs = replicate_batch_across_ep(inputs, self.ep_config)
        if self.is_moe:
            from liquid_finetune.training.moe_utils.memory_trace import (
                write_memory_trace_event,
            )

            write_memory_trace_event("train_step_start", step=self._memory_trace_step())
        loss = super().training_step(model, inputs, *args, **kwargs)
        if self.is_moe:
            write_memory_trace_event("after_backward", step=self._memory_trace_step())
        return loss

    def log(self, logs: dict[str, float], *args, **kwargs) -> None:
        if self.is_vlm:
            from liquid_finetune.training.utils.vlm_optimizer import log_per_group_lrs

            log_per_group_lrs(self.optimizer, self._optimizer_group_names, logs)
        super().log(logs, *args, **kwargs)


class ShardedDataLoaderMixin:
    """Load datasets already sharded by the execution runtime.

    The runtime owns distributed sharding, so this returns plain DataLoaders
    to avoid double-sharding. Uses
    args.per_device_train_batch_size directly (NOT self._train_batch_size,
    which HF Trainer auto-multiplies by world_size).
    """

    def _dataloader_kwargs(self, *, training: bool) -> dict:
        """Translate HF dataloader arguments for the runtime-sharded loader.

        Ray owns distributed sharding, so this only configures local PyTorch
        loading. Worker-only options must not be passed with ``num_workers=0``.
        """
        num_workers = int(getattr(self.args, "dataloader_num_workers", 0) or 0)
        if num_workers < 0:
            raise ValueError("dataloader_num_workers must be non-negative")

        kwargs = {
            "num_workers": num_workers,
            "pin_memory": bool(getattr(self.args, "dataloader_pin_memory", True)),
        }
        if training:
            kwargs["drop_last"] = bool(
                getattr(self.args, "dataloader_drop_last", False)
            )

        if num_workers > 0:
            # Models initialize CUDA/ROCm before Trainer builds its DataLoader.
            # Spawn avoids forking an initialized accelerator runtime while
            # retaining asynchronous preprocessing on the direct local path.
            if torch.cuda.is_initialized():
                kwargs["multiprocessing_context"] = "spawn"
            prefetch_factor = getattr(self.args, "dataloader_prefetch_factor", None)
            if prefetch_factor is not None:
                prefetch_factor = int(prefetch_factor)
                if prefetch_factor < 1:
                    raise ValueError("dataloader_prefetch_factor must be positive")
                kwargs["prefetch_factor"] = prefetch_factor
            kwargs["persistent_workers"] = bool(
                getattr(self.args, "dataloader_persistent_workers", False)
            )

        return kwargs

    def get_train_dataloader(self):
        batch_size = self.args.per_device_train_batch_size
        sampler = None
        dataloader_kwargs = self._dataloader_kwargs(training=True)
        group_generator = None
        if getattr(self.args, "seed", None) is not None:
            seed = int(self.args.seed)
            if getattr(self, "ep_config", None) is not None:
                seed += int(self.ep_config["dp_rank"])
                dataloader_kwargs["drop_last"] = True
            group_generator = torch.Generator().manual_seed(seed)

        if getattr(self, "group_by_image_tiles", False):
            sampler = get_tile_count_grouped_sampler(
                self.train_dataset,
                batch_size,
                generator=group_generator,
            )

        if sampler is None and getattr(self.args, "group_by_length", False):
            sampler = get_length_grouped_sampler(
                self.train_dataset,
                batch_size,
                generator=group_generator,
            )
        if sampler is None and group_generator is not None:
            dataloader_kwargs["generator"] = group_generator

        return DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            collate_fn=self.data_collator,
            shuffle=sampler is None,
            sampler=sampler,
            **dataloader_kwargs,
        )

    def get_eval_dataloader(self, eval_dataset=None):
        if eval_dataset is None:
            eval_dataset = self.eval_dataset
        if eval_dataset is None:
            raise ValueError("No evaluation dataset configured for this run")
        kwargs = self._dataloader_kwargs(training=False)
        if getattr(self, "ep_config", None) is not None:
            kwargs["drop_last"] = True
        return DataLoader(
            eval_dataset,
            batch_size=self.args.per_device_eval_batch_size,
            collate_fn=self.data_collator,
            **kwargs,
        )


class CausalLMLossTokenCountMixin:
    """Align Trainer token counts with decoder-only causal-LM loss targets.

    Transformers 5.3 counts non-ignored labels before the model shifts them,
    while the causal loss in this repository scores labels[..., 1:].
    Passing shifted labels through to the upstream helper preserves its
    distributed gathering and device handling while keeping the denominator
    aligned with the scored tokens.
    """

    def _get_num_items_in_batch(self, batch_samples, device):
        if not batch_samples or "labels" not in batch_samples[0]:
            return super()._get_num_items_in_batch(batch_samples, device)

        shifted_samples = []
        for batch in batch_samples:
            shifted_batch = dict(batch)
            shifted_batch["labels"] = batch["labels"][..., 1:]
            shifted_samples.append(shifted_batch)
        return super()._get_num_items_in_batch(shifted_samples, device)


def validate_manual_sharded_training_args(
    config_kwargs: dict,
    *,
    checkpoint_format: str | None = None,
) -> None:
    """Reject Trainer args that conflict with the manual-sharded runtime."""
    if config_kwargs.get("gradient_checkpointing"):
        raise ValueError(
            "gradient_checkpointing=True is not supported in manual-sharded EP/FSDP2 "
            "runs. This path already applies activation checkpointing in the FSDP2 "
            "wrapper; remove gradient_checkpointing from training_config."
        )
    checkpoint_format = checkpoint_format or config_kwargs.get(
        "manual_sharded_checkpoint_format"
    )
    if checkpoint_format is not None:
        try:
            normalize_manual_sharded_checkpoint_format(checkpoint_format)
        except ValueError as exc:
            raise ValueError(
                "manual_sharded_checkpoint_format must be one of "
                f"{sorted(MANUAL_SHARDED_CHECKPOINT_FORMATS)}"
            ) from exc


class ManualShardedCheckpointMixin:
    """Trainer overrides for manual-sharded MoE runs.

    This mixin does not implement sharding itself. It only routes Trainer save/load
    hooks to the repository's manual-sharded checkpoint format so EP and non-EP MoE
    runs share one checkpoint contract.
    """

    manual_sharded: bool
    ep_config: dict | None
    run_name_template: str | None = None
    checkpoint_staging_dir: str | None = None
    manual_sharded_checkpoint_format: str = "hf"
    manual_sharded_export_metadata: dict | None = None

    def get_manual_sharded_export_metadata(self) -> dict:
        return finalize_manual_sharded_export_metadata(
            self.manual_sharded_export_metadata,
            processing_class=getattr(self, "processing_class", None),
        )

    def create_accelerator_and_postprocess(self):
        super().create_accelerator_and_postprocess()
        if getattr(self, "manual_sharded", False):

            def _manual_prepare_model(
                model, device_placement=None, evaluation_mode=False
            ):
                if evaluation_mode and device_placement is not False:
                    model = model.to(self.accelerator.device)
                self.accelerator._models.append(model)
                return model

            self.accelerator.prepare_model = _manual_prepare_model

    def save_model(self, output_dir: str | None = None, _internal_call: bool = False):
        if not getattr(self, "manual_sharded", False):
            return super().save_model(output_dir, _internal_call)

        output_dir = output_dir or self.args.output_dir
        mode_name = "EP" if self.ep_config is not None else "FSDP2"
        logger.info("%s trainer save_model start output_dir=%s", mode_name, output_dir)
        save_manual_sharded_model_export(
            model=self.model,
            accelerator=self.accelerator,
            output_dir=output_dir,
            processing_class=self.processing_class,
            data_collator=self.data_collator,
            training_args=self.args,
            ep_group=self.ep_config["ep_group"] if self.ep_config is not None else None,
            checkpoint_staging_dir=getattr(self, "checkpoint_staging_dir", None),
            export_metadata=self.get_manual_sharded_export_metadata(),
        )
        logger.info("%s trainer save_model end output_dir=%s", mode_name, output_dir)

    def _save_checkpoint(self, model, trial) -> None:
        if not getattr(self, "manual_sharded", False):
            return super()._save_checkpoint(model, trial)

        step = getattr(getattr(self, "state", None), "global_step", None)
        output_dir = getattr(getattr(self, "args", None), "output_dir", None)
        mode_name = "EP" if self.ep_config is not None else "FSDP2"
        logger.info(
            "%s trainer _save_checkpoint start step=%s output_dir=%s",
            mode_name,
            step,
            output_dir,
        )
        save_manual_sharded_checkpoint(
            trainer=self,
            model=model,
            trial=trial,
            checkpoint_format=getattr(self, "manual_sharded_checkpoint_format", "hf"),
            ep_group=self.ep_config["ep_group"] if self.ep_config is not None else None,
            export_metadata=self.get_manual_sharded_export_metadata(),
        )
        logger.info("%s trainer _save_checkpoint end step=%s", mode_name, step)

    def _load_from_checkpoint(self, resume_from_checkpoint: str, model=None) -> None:
        if not getattr(self, "manual_sharded", False):
            return super()._load_from_checkpoint(resume_from_checkpoint, model)

        model = model or self.model
        loaded = load_manual_sharded_model_checkpoint(
            model=model,
            checkpoint_dir=resume_from_checkpoint,
        )
        if not loaded:
            return super()._load_from_checkpoint(resume_from_checkpoint, model)

    def _load_optimizer_and_scheduler(self, checkpoint: str | None) -> None:
        if not getattr(self, "manual_sharded", False):
            return super()._load_optimizer_and_scheduler(checkpoint)
        if checkpoint is None:
            return
        loaded = load_manual_sharded_optimizer_checkpoint(
            trainer=self,
            checkpoint_dir=checkpoint,
        )
        if not loaded:
            return super()._load_optimizer_and_scheduler(checkpoint)
