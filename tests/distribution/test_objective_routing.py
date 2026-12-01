import pytest

from liquid_finetune.config import DatasetConfig, JobConfig, materialize_job_config
from liquid_finetune.training import TRAINING_OBJECTIVES, resolve_training_loop
from liquid_finetune.training.objectives import objective_name


def test_training_targets_are_objectives_not_model_variants():
    assert set(TRAINING_OBJECTIVES) == {
        "sft",
        "dpo",
        "kto",
        "grpo",
        "embedding",
        "colbert",
    }


def test_legacy_model_variant_names_route_to_one_objective_loop():
    for alias, objective in {
        "vlm_sft": "sft",
        "moe_sft": "sft",
        "vlm_dpo": "dpo",
        "moe_dpo": "dpo",
        "vlm_grpo": "grpo",
    }.items():
        assert objective_name(alias) == objective
        assert resolve_training_loop(alias) is resolve_training_loop(objective)


def test_canonical_objective_selects_vision_defaults_from_dataset(tmp_path):
    data = tmp_path / "data.jsonl"
    data.write_text("{}\n")
    config = JobConfig(
        project_name="vision-defaults",
        training_type="sft",
        model_name="LiquidAI/LFM3-VL-450M",
        dataset=DatasetConfig(path=str(data), type="vlm_sft"),
    )

    resolved = materialize_job_config(config)

    assert resolved.training_type == "sft"
    assert resolved.training_config.value["per_device_train_batch_size"] == 1
    assert resolved.training_config.value["dataloader_num_workers"] == 2


def test_objective_and_dataset_must_match(tmp_path):
    data = tmp_path / "data.jsonl"
    data.write_text("{}\n")

    with pytest.raises(ValueError, match="matching training_type"):
        JobConfig(
            training_type="sft",
            dataset=DatasetConfig(path=str(data), type="dpo"),
        )
