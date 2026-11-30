import pytest
import yaml

from conftest import (
    assert_checkpoints_exist,
    assert_local_model_saved,
    assert_training_result,
    requires_multi_gpu,
    requires_single_gpu,
    run_e2e_training,
    run_local_e2e_training,
)

pytestmark = pytest.mark.moe

FIXTURES = __import__("pathlib").Path(__file__).parent / "fixtures"


def _write_ep_config(tmp_path, training_type: str, ep_size: int) -> str:
    fixture = {
        "moe_sft": "e2e_moe_sft_lora.yaml",
        "moe_dpo": "e2e_moe_dpo_lora.yaml",
    }[training_type]
    config = yaml.safe_load((FIXTURES / fixture).read_text())
    config["project_name"] = f"e2e_{training_type}_ep{ep_size}"
    config["training_type"] = training_type
    config["dataset"].update({"limit": 16, "test_size": 0.25})
    config["training_config"].update(
        {
            "max_steps": 2,
            "logging_steps": 1,
            "eval_strategy": "steps",
            "eval_steps": 2,
            "save_strategy": "no",
            "gradient_accumulation_steps": 1,
            "moe_training": {
                "expert_parallel_size": ep_size,
                "aux_loss_coef": 0.01,
                "z_loss_coef": 0.001,
            },
        }
    )
    path = tmp_path / f"{training_type}_ep{ep_size}.yaml"
    path.write_text(yaml.safe_dump(config))
    return str(path)


# === MoE SFT with LoRA (DeepSpeed stage 0 path) ===


class TestMoESFTLoRA:
    @requires_multi_gpu
    def test_training_completes_and_learns(self, e2e_output_dir):
        config_path = str(FIXTURES / "e2e_moe_sft_lora.yaml")
        result = run_e2e_training(config_path, e2e_output_dir)
        assert_training_result(result, max_eval_loss=7.0, check_loss_trend=False)

    @pytest.mark.single_gpu
    @requires_single_gpu
    def test_local_single_gpu_training(self, e2e_output_dir):
        config_path = str(FIXTURES / "e2e_moe_sft_lora.yaml")
        run_local_e2e_training(config_path, e2e_output_dir)
        assert_local_model_saved(e2e_output_dir)


# === MoE SFT full fine-tune (FSDP path) ===


class TestMoESFTFull:
    @requires_multi_gpu
    def test_training_completes_learns_and_checkpoints(self, e2e_output_dir):
        config_path = str(FIXTURES / "e2e_moe_sft_full.yaml")
        result = run_e2e_training(config_path, e2e_output_dir)
        assert_training_result(result)

        assert_checkpoints_exist(e2e_output_dir)


class TestMoEDPOLoRA:
    @requires_multi_gpu
    def test_training_completes_and_learns(self, e2e_output_dir):
        result = run_e2e_training(
            str(FIXTURES / "e2e_moe_dpo_lora.yaml"), e2e_output_dir
        )
        assert_training_result(result, check_loss_trend=False)

    @pytest.mark.single_gpu
    @requires_single_gpu
    def test_local_single_gpu_training(self, e2e_output_dir):
        run_local_e2e_training(str(FIXTURES / "e2e_moe_dpo_lora.yaml"), e2e_output_dir)
        assert_local_model_saved(e2e_output_dir)


class TestMoEExpertParallel:
    @pytest.mark.parametrize("training_type", ["moe_sft", "moe_dpo"])
    @pytest.mark.parametrize("ep_size", [2, 4], ids=["ep2", "ep4"])
    @requires_multi_gpu
    def test_training(self, training_type, ep_size, e2e_output_dir, tmp_path):
        result = run_e2e_training(
            _write_ep_config(tmp_path, training_type, ep_size), e2e_output_dir
        )
        assert_training_result(
            result,
            max_eval_loss=7.0 if training_type == "moe_sft" else 5.0,
            check_loss_trend=False,
        )
        assert_local_model_saved(e2e_output_dir)
