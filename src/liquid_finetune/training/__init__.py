from importlib import import_module
from typing import TYPE_CHECKING, Callable

from liquid_finetune.training.types import objective_name

if TYPE_CHECKING:
    from liquid_finetune.distribution.runtime import TrainContext


TRAINING_LOOP_TARGETS = {
    "sft": ("liquid_finetune.training.sft", "train"),
    "dpo": ("liquid_finetune.training.dpo", "train"),
    "kto": ("liquid_finetune.training.kto", "train"),
    "embedding": ("liquid_finetune.training.embedding", "train"),
    "colbert": ("liquid_finetune.training.colbert", "train"),
    "grpo": ("liquid_finetune.training.grpo", "train"),
}

# Ray splits these datasets across workers. Datasets omitted from each tuple are
# replicated, which lets rank zero report metrics over the complete eval set.
TRAINING_DATASETS_TO_SPLIT = {
    "embedding": ("train",),
    "colbert": ("train",),
    "grpo": (),
}


def resolve_training_loop(name: str) -> Callable[["TrainContext"], object]:
    """Import one objective only after the runtime assigned worker devices."""
    name = objective_name(name)
    try:
        module_name, attr = TRAINING_LOOP_TARGETS[name]
    except KeyError as exc:
        raise ValueError(
            f"Invalid training type: {name}. Available: {list(TRAINING_LOOP_TARGETS)}"
        ) from exc
    return getattr(import_module(module_name), attr)


def worker_main(context: "TrainContext"):
    from liquid_finetune.checkpointing.callback import configure_metric_reporter

    configure_metric_reporter(context.runtime.report)
    return resolve_training_loop(context.config["training_type"])(context)


def __getattr__(name: str):
    loop_names = {
        "sft_run": "sft",
        "dpo_run": "dpo",
        "kto_run": "kto",
        "embedding_run": "embedding",
        "colbert_run": "colbert",
        "grpo_run": "grpo",
    }
    if name in loop_names:
        module_name, _ = TRAINING_LOOP_TARGETS[loop_names[name]]
        return getattr(import_module(module_name), name)
    raise AttributeError(name)


__all__ = [
    "TRAINING_LOOP_TARGETS",
    "TRAINING_DATASETS_TO_SPLIT",
    "resolve_training_loop",
    "worker_main",
    "sft_run",
    "dpo_run",
    "kto_run",
    "embedding_run",
    "colbert_run",
    "grpo_run",
]
