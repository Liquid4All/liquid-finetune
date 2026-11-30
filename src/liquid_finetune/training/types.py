OBJECTIVE_ALIASES = {
    "vlm_sft": "sft",
    "moe_sft": "sft",
    "vlm_dpo": "dpo",
    "moe_dpo": "dpo",
    "vlm_grpo": "grpo",
}

VISION_DATASET_TYPES = frozenset({"vlm_sft", "vlm_dpo", "vlm_grpo"})


def objective_name(training_type: str) -> str:
    return OBJECTIVE_ALIASES.get(training_type, training_type)


def is_vision_dataset(dataset_type: str | None) -> bool:
    return dataset_type in VISION_DATASET_TYPES


def pretokenizes_text(training_type: str, dataset_type: str | None) -> bool:
    return objective_name(training_type) in {"sft", "dpo"} and not is_vision_dataset(
        dataset_type
    )
