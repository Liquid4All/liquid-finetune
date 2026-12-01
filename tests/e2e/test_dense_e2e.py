import pytest
import yaml

from conftest import (
    assert_checkpoints_exist,
    assert_eval_callback_logged,
    assert_hf_export_reloads_and_generates,
    assert_local_model_saved,
    assert_training_result,
    requires_gpu,
    requires_single_gpu,
    run_e2e_training,
    run_local_e2e_training,
)

pytestmark = pytest.mark.dense

FIXTURES = __import__("pathlib").Path(__file__).parent / "fixtures"


# === Dense SFT with LoRA ===


class TestDenseSFTLoRA:
    @requires_gpu
    def test_training_completes_and_learns(self, e2e_output_dir):
        config_path = str(FIXTURES / "e2e_sft_lora.yaml")
        result = run_e2e_training(config_path, e2e_output_dir)
        assert_training_result(result, max_eval_loss=7.0, check_loss_trend=False)
        assert_eval_callback_logged(result)

    @pytest.mark.single_gpu
    @requires_single_gpu
    def test_local_single_gpu_training(self, e2e_output_dir):
        config_path = str(FIXTURES / "e2e_sft_lora.yaml")
        run_local_e2e_training(config_path, e2e_output_dir)
        assert_local_model_saved(e2e_output_dir)

    @pytest.mark.single_gpu
    @requires_single_gpu
    def test_checkpoint_resume_matches_uninterrupted(self, e2e_output_dir, tmp_path):
        config = yaml.safe_load((FIXTURES / "e2e_sft_lora.yaml").read_text())
        config["dataset"]["limit"] = 32
        config["training_config"].update(
            {
                "eval_strategy": "no",
                "logging_steps": 1,
                "lr_scheduler_type": "constant",
                "save_steps": 1,
                "save_strategy": "steps",
            }
        )
        config.pop("evals", None)
        config_path = tmp_path / "resume.yaml"
        config_path.write_text(yaml.safe_dump(config))

        resume_dir = e2e_output_dir / "resume"
        interrupted = run_local_e2e_training(str(config_path), resume_dir, max_steps=2)
        checkpoints = list(resume_dir.rglob("trainer_state.json"))
        assert checkpoints, "The interrupted run did not write a resumable checkpoint"
        checkpoint = max(checkpoints, key=lambda path: path.stat().st_mtime).parent

        config["training_config"]["resume_from_checkpoint"] = str(checkpoint)
        config_path.write_text(yaml.safe_dump(config))
        resumed = run_local_e2e_training(str(config_path), resume_dir, max_steps=4)

        config["training_config"].pop("resume_from_checkpoint")
        config_path.write_text(yaml.safe_dump(config))
        uninterrupted = run_local_e2e_training(
            str(config_path), e2e_output_dir / "uninterrupted", max_steps=4
        )

        resumed_loss = resumed.metrics["loss_history"][-1]
        uninterrupted_loss = uninterrupted.metrics["loss_history"][-1]
        tolerance = 5e-3
        assert interrupted.metrics["loss_history"] == pytest.approx(
            uninterrupted.metrics["loss_history"][:2], abs=tolerance
        )
        assert resumed_loss == pytest.approx(uninterrupted_loss, abs=tolerance)


# === Dense SFT full fine-tune ===


class TestDenseSFTFull:
    @requires_gpu
    def test_training_completes_learns_and_checkpoints(self, e2e_output_dir):
        config_path = str(FIXTURES / "e2e_sft_full.yaml")
        result = run_e2e_training(config_path, e2e_output_dir)
        assert_training_result(result)
        assert_eval_callback_logged(result)

        assert_checkpoints_exist(e2e_output_dir)


# === Dense DPO with LoRA ===


class TestDenseDPOLoRA:
    @requires_gpu
    def test_training_completes_and_learns(self, e2e_output_dir):
        config_path = str(FIXTURES / "e2e_dpo_lora.yaml")
        result = run_e2e_training(config_path, e2e_output_dir)
        assert_training_result(result, check_loss_trend=False)
        assert_eval_callback_logged(result)

    @pytest.mark.single_gpu
    @requires_single_gpu
    def test_local_single_gpu_training(self, e2e_output_dir):
        config_path = str(FIXTURES / "e2e_dpo_lora.yaml")
        run_local_e2e_training(config_path, e2e_output_dir)
        assert_local_model_saved(e2e_output_dir)


class TestLFM3:
    @pytest.mark.parametrize("fixture_name", ["e2e_sft_lora.yaml", "e2e_sft_full.yaml"])
    @requires_gpu
    def test_sft_training_completes_and_checkpoints(
        self, fixture_name, e2e_output_dir, tmp_path
    ):
        config = yaml.safe_load((FIXTURES / fixture_name).read_text())
        config["project_name"] = "e2e_lfm3_sft"
        config["model_name"] = "LiquidAI/LFM3-1.7B"
        config["dataset"]["limit"] = 40
        config["evals"]["benchmarks"][0]["path"] = str(FIXTURES / "tiny_eval.jsonl")
        config["training_config"].update(
            {
                "assistant_only_loss": True,
                "logging_steps": 2,
                "save_strategy": "epoch",
                "trust_remote_code": True,
            }
        )
        config_path = tmp_path / "lfm3_sft.yaml"
        config_path.write_text(yaml.safe_dump(config))

        result = run_e2e_training(str(config_path), e2e_output_dir)
        assert_training_result(result, max_eval_loss=7.0, check_loss_trend=False)
        assert_eval_callback_logged(result)
        assert_checkpoints_exist(e2e_output_dir)
        assert_hf_export_reloads_and_generates(e2e_output_dir, modality="text")
        if fixture_name == "e2e_sft_lora.yaml":
            checkpoints = sorted(
                state.parent for state in e2e_output_dir.rglob("trainer_state.json")
            )
            assert checkpoints
            config["training_config"].update(
                {
                    "resume_from_checkpoint": str(checkpoints[-1]),
                    "num_train_epochs": 2,
                    "save_strategy": "no",
                }
            )
            config_path.write_text(yaml.safe_dump(config))
            resumed = run_e2e_training(str(config_path), e2e_output_dir)
            assert_training_result(resumed, max_eval_loss=7.0, check_loss_trend=False)

    @pytest.mark.parametrize("fixture_name", ["e2e_dpo_lora.yaml", "e2e_dpo_full.yaml"])
    @requires_gpu
    def test_dpo_training_completes_and_checkpoints(
        self, fixture_name, e2e_output_dir, tmp_path
    ):
        config = yaml.safe_load((FIXTURES / fixture_name).read_text())
        config["project_name"] = "e2e_lfm3_dpo"
        config["model_name"] = "LiquidAI/LFM3-1.7B"
        config["dataset"]["limit"] = 40
        config["evals"]["benchmarks"][0]["path"] = str(FIXTURES / "tiny_eval.jsonl")
        config["training_config"].update(
            {
                "logging_steps": 2,
                "save_strategy": "epoch",
                "trust_remote_code": True,
            }
        )
        config_path = tmp_path / "lfm3_dpo.yaml"
        config_path.write_text(yaml.safe_dump(config))

        result = run_e2e_training(str(config_path), e2e_output_dir)
        assert_training_result(result, check_loss_trend=False)
        assert_eval_callback_logged(result)
        assert_checkpoints_exist(e2e_output_dir)


# === Dense DPO full fine-tune ===


class TestDenseDPOFull:
    @requires_gpu
    def test_training_completes_learns_and_checkpoints(self, e2e_output_dir):
        config_path = str(FIXTURES / "e2e_dpo_full.yaml")
        result = run_e2e_training(config_path, e2e_output_dir)
        assert_training_result(result, check_loss_trend=False)
        assert_eval_callback_logged(result)

        assert_checkpoints_exist(e2e_output_dir)
