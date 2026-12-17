import shutil

import pytest
import torch
import yaml
from conftest import (
    assert_checkpoints_exist,
    assert_hf_export_reloads_and_generates,
    assert_training_result,
    load_checkpoint_tensor,
    requires_gpu,
    run_e2e_training,
)

pytestmark = pytest.mark.dense

FIXTURES = __import__("pathlib").Path(__file__).parent / "fixtures"


def _train_and_find_export(
    e2e_output_dir, tmp_path, project, *, num_draft_tokens=1, **training
):
    """Run the public ``mtp:`` job path and return its start point and export."""
    config = yaml.safe_load((FIXTURES / "e2e_sft_full.yaml").read_text())
    config["project_name"] = project
    config["model_name"] = "LiquidAI/LFM3-1.7B"
    config["mtp"] = {
        "num_draft_tokens": num_draft_tokens,
        "objective": "hard",
    }
    config["evals"]["benchmarks"][0]["path"] = str(FIXTURES / "tiny_eval.jsonl")
    config["training_config"].update(
        {
            "assistant_only_loss": True,
            "learning_rate": 1e-4,
            "logging_steps": 10,
            "save_strategy": "epoch",
            **training,
        }
    )
    config_path = tmp_path / f"{project}.yaml"
    config_path.write_text(yaml.safe_dump(config))

    result = run_e2e_training(str(config_path), e2e_output_dir)
    assert_training_result(result, max_eval_loss=20.0)
    assert_checkpoints_exist(e2e_output_dir)

    starts = sorted(e2e_output_dir.rglob("mtp_start"))
    assert len(starts) == 1
    start = starts[0]
    exports = sorted(
        config.parent
        for config in e2e_output_dir.rglob("config.json")
        if config.parent != start
        if (config.parent / "model.safetensors").exists()
        or (config.parent / "model.safetensors.index.json").exists()
    )
    assert exports
    return start, exports[-1]


class TestLFM3MTP:
    @requires_gpu
    def test_heads_train_export_and_reload(self, e2e_output_dir, tmp_path):
        start, exported = _train_and_find_export(
            e2e_output_dir, tmp_path, "e2e_lfm3_mtp_heads"
        )
        backbone_before = load_checkpoint_tensor(
            start, "model.layers.0.operator_norm.weight"
        )
        mtp_before = load_checkpoint_tensor(start, "mtp.fc.weight")
        torch.testing.assert_close(
            load_checkpoint_tensor(exported, "model.layers.0.operator_norm.weight"),
            backbone_before,
            rtol=0,
            atol=0,
        )
        assert not torch.equal(
            load_checkpoint_tensor(exported, "mtp.fc.weight"), mtp_before
        )
        shutil.rmtree(start)
        assert_hf_export_reloads_and_generates(e2e_output_dir, modality="text")

    @requires_gpu
    def test_packed_second_module_trains_without_a_kernel_fault(
        self, e2e_output_dir, tmp_path
    ):
        """padding_free packs the batch into one row, which FlashAttention-2 splits into documents
        using the draft modules' position ids; modules past the first used to hand it invalid
        boundaries (a GPU memory fault that no CPU attention path reproduces)."""
        start, exported = _train_and_find_export(
            e2e_output_dir,
            tmp_path,
            "e2e_lfm3_mtp_packed",
            num_draft_tokens=2,
            padding_free=True,
        )
        backbone_before = load_checkpoint_tensor(
            start, "model.layers.0.operator_norm.weight"
        )
        second_before = load_checkpoint_tensor(start, "mtp2.fc.weight")
        torch.testing.assert_close(
            load_checkpoint_tensor(exported, "model.layers.0.operator_norm.weight"),
            backbone_before,
            rtol=0,
            atol=0,
        )
        assert not torch.equal(
            load_checkpoint_tensor(exported, "mtp2.fc.weight"), second_before
        )
