from importlib import import_module
from typing import TYPE_CHECKING, Callable

from liquid_finetune.training.objectives import objective_name

if TYPE_CHECKING:
    from liquid_finetune.distribution.runtime import TrainContext


TRAINING_OBJECTIVES = ("sft", "dpo", "kto", "embedding", "colbert", "grpo")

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
    if name not in TRAINING_OBJECTIVES:
        raise ValueError(
            f"Invalid training type: {name}. Available: {list(TRAINING_OBJECTIVES)}"
        )
    return import_module(f"liquid_finetune.training.{name}").train


def worker_main(context: "TrainContext"):
    from liquid_finetune.checkpointing.callback import configure_metric_reporter

    configure_metric_reporter(context.runtime.report)
    return resolve_training_loop(context.config["training_type"])(context)


def __getattr__(name: str):
    objective = name.removesuffix("_run")
    if name.endswith("_run") and objective in TRAINING_OBJECTIVES:
        return getattr(import_module(f"liquid_finetune.training.{objective}"), name)
    raise AttributeError(name)


__all__ = [
    "TRAINING_OBJECTIVES",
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
