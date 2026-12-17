import math
import os
import pathlib
import re
import shutil

import pytest
import torch
import yaml

from liquid_finetune import LIQUID_FINETUNE_DIR

# === Ray temp dir ===
_RAY_TMPDIR = pathlib.Path(
    os.environ.get("RAY_TMPDIR", f"/tmp/{os.environ.get('USER', 'default')}/ray")
)
_RAY_TMPDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("RAY_TMPDIR", str(_RAY_TMPDIR))

# === E2E test output dir ===

_DEFAULT_TEST_RESULTS_DIR = LIQUID_FINETUNE_DIR / ".test-results" / "e2e"


def _e2e_test_results_dir() -> pathlib.Path:
    output_dir = os.environ.get("OUTPUT_DIR")
    if output_dir:
        return pathlib.Path(output_dir).expanduser().resolve()
    return _DEFAULT_TEST_RESULTS_DIR


# === CLI flag registration ===


def pytest_addoption(parser):
    parser.addoption("--configs", action="store_true", help="Run only config tests")
    parser.addoption("--dense", action="store_true", help="Run only dense GPU tests")
    parser.addoption("--vlm", action="store_true", help="Run only VLM GPU tests")
    parser.addoption("--moe", action="store_true", help="Run only MoE GPU tests")
    parser.addoption(
        "--retrieval", action="store_true", help="Run only retrieval GPU tests"
    )


def pytest_collection_modifyitems(config, items):
    e2e_items = [item for item in items if _is_e2e_item(item)]
    e2e_mode = os.environ.get("LIQUID_E2E_MODE")
    if e2e_items and len(e2e_items) > 1:
        if not os.environ.get("SLURM_JOB_ID"):
            raise pytest.UsageError(
                "The E2E suite must be submitted through SLURM. Run "
                "tests/e2e/slurm/submit_e2e_tests.sh for the full suite, or "
                "select one individual E2E test when debugging on a local GPU."
            )
        if e2e_mode not in {"ray", "local"}:
            raise pytest.UsageError(
                "Full E2E runs must use the supplied two-job SLURM launcher. "
                "Set LIQUID_E2E_MODE through "
                "tests/e2e/slurm/submit_e2e_tests.sh."
            )

    if e2e_mode == "ray":
        items[:] = [item for item in items if not item.get_closest_marker("single_gpu")]
    elif e2e_mode == "local":
        items[:] = [item for item in items if item.get_closest_marker("single_gpu")]

    flag_mark_map = {
        "configs": "configs",
        "dense": "dense",
        "vlm": "vlm",
        "moe": "moe",
        "retrieval": "retrieval",
    }
    active = [
        mark
        for flag, mark in flag_mark_map.items()
        if config.getoption(flag, default=False)
    ]

    if not active:
        return

    skip = pytest.mark.skip(reason="Not selected by CLI flags")
    for item in items:
        item_marks = {m.name for m in item.iter_markers()}
        if not item_marks.intersection(active):
            item.add_marker(skip)


def _is_e2e_item(item) -> bool:
    return pathlib.Path(str(item.fspath)).parent.name == "e2e"


def pytest_runtest_setup(item):
    if not item.get_closest_marker("requires_multi_gpu"):
        return
    if not torch.cuda.is_available():
        pytest.skip("Requires 2+ GPUs; no GPU is available")
    if torch.cuda.device_count() < 2:
        pytest.fail(
            "This E2E test requires 2+ GPUs, but only one GPU is visible. "
            "Submit it through tests/e2e/slurm/submit_e2e_tests.sh or allocate "
            "a multi-GPU SLURM job."
        )


# === Skip markers ===

requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="No GPU available",
)

requires_multi_gpu = pytest.mark.requires_multi_gpu

requires_single_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() != 1,
    reason="Requires exactly 1 GPU",
)


# === Shared fixtures ===


@pytest.fixture
def job_configs_dir():
    return LIQUID_FINETUNE_DIR / "job_configs"


@pytest.fixture
def sft_config_path(job_configs_dir):
    return str(job_configs_dir / "sft_example.yaml")


@pytest.fixture
def dpo_config_path(job_configs_dir):
    return str(job_configs_dir / "dpo_example.yaml")


@pytest.fixture
def kto_config_path(job_configs_dir):
    return str(job_configs_dir / "kto_example.yaml")


@pytest.fixture
def distill_config_path(job_configs_dir):
    return str(job_configs_dir / "distill_example.yaml")


@pytest.fixture
def vlm_config_path(job_configs_dir):
    return str(job_configs_dir / "vlm_sft_example.yaml")


@pytest.fixture
def moe_sft_config_path(job_configs_dir):
    return str(job_configs_dir / "moe_sft_example.yaml")


@pytest.fixture
def moe_dpo_config_path(job_configs_dir):
    return str(job_configs_dir / "moe_dpo_example.yaml")


BASE_SFT_DATASET = {
    "path": "HuggingFaceTB/smoltalk",
    "type": "sft",
    "limit": 10,
    "test_size": 0.2,
    "subset": "all",
}

BASE_DPO_DATASET = {
    "path": "mlabonne/orpo-dpo-mix-40k",
    "type": "dpo",
    "limit": 10,
    "test_size": 0.2,
    "subset": "default",
}


def write_config(config: dict, tmp_path: pathlib.Path) -> str:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.dump(config))
    return str(path)


# === E2E training helper ===


@pytest.fixture
def e2e_output_dir():
    """Provide the configured e2e output dir, cleaned up after each test."""
    test_results_dir = _e2e_test_results_dir()
    test_results_dir.mkdir(parents=True, exist_ok=True)
    yield test_results_dir
    shutil.rmtree(test_results_dir, ignore_errors=True)


def run_local_e2e_training(
    config_path: str, output_dir: pathlib.Path, *, max_steps: int = 2
):
    """Run a short job through the explicit native local single-GPU path."""
    previous_output_dir = os.environ.get("OUTPUT_DIR")
    previous_launcher = os.environ.get("LIQUID_LAUNCHER")
    os.environ["OUTPUT_DIR"] = str(output_dir)
    os.environ["LIQUID_LAUNCHER"] = "local"
    try:
        from liquid_finetune.config.parser import (
            materialize_job_config,
            parse_job_config,
        )
        from liquid_finetune.distribution.local_trainer import (
            local_trainer,
            should_use_local,
        )

        job_config = materialize_job_config(parse_job_config(config_path))
        job_config_dict = job_config.to_dict()
        job_config_dict["training_config"]["max_steps"] = max_steps
        assert should_use_local(job_config_dict), "Expected local single-GPU dispatch"
        local_trainer(job_config_dict)
    finally:
        if previous_output_dir is None:
            os.environ.pop("OUTPUT_DIR", None)
        else:
            os.environ["OUTPUT_DIR"] = previous_output_dir
        if previous_launcher is None:
            os.environ.pop("LIQUID_LAUNCHER", None)
        else:
            os.environ["LIQUID_LAUNCHER"] = previous_launcher


def assert_local_model_saved(output_dir: pathlib.Path):
    assert any(output_dir.rglob("config.json")), (
        f"No merged local model found under {output_dir}"
    )


def assert_hf_export_reloads_and_generates(
    output_dir: pathlib.Path, *, modality: str, image_path: str | None = None
):
    """Reload a produced HF artifact and execute one real generation."""
    import gc

    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoProcessor,
        AutoTokenizer,
    )

    candidates = sorted(
        config.parent
        for config in output_dir.rglob("config.json")
        if (config.parent / "model.safetensors").exists()
        or (config.parent / "model.safetensors.index.json").exists()
    )
    assert candidates, f"No reloadable HF export found under {output_dir}"
    model_dir = candidates[-1]

    if modality == "text":
        processor = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, trust_remote_code=True, dtype=torch.bfloat16
        ).to("cuda")
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": "Reply with one word."}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda")
        output = model.generate(**prompt, max_new_tokens=2)
    else:
        from PIL import Image

        assert image_path is not None
        processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            model_dir, trust_remote_code=True, dtype=torch.bfloat16
        ).to("cuda")
        with Image.open(image_path).convert("RGB") as image:
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": "Name the dominant color."},
                    ],
                }
            ]
            inputs = processor.apply_chat_template(
                conversation,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cuda")
            output = model.generate(**inputs, max_new_tokens=2)

    assert output.shape[-1] >= 1
    del model, processor, output
    gc.collect()
    torch.cuda.empty_cache()


def run_e2e_training(config_path: str, output_dir: pathlib.Path):
    """Run a normal E2E case through Ray and return its Result."""
    previous_output_dir = os.environ.get("OUTPUT_DIR")
    previous_launcher = os.environ.get("LIQUID_LAUNCHER")
    os.environ["OUTPUT_DIR"] = str(output_dir)
    os.environ["LIQUID_LAUNCHER"] = "ray"
    try:
        from liquid_finetune.cli.main import run_config

        return run_config(config_path)
    finally:
        if previous_output_dir is None:
            os.environ.pop("OUTPUT_DIR", None)
        else:
            os.environ["OUTPUT_DIR"] = previous_output_dir
        if previous_launcher is None:
            os.environ.pop("LIQUID_LAUNCHER", None)
        else:
            os.environ["LIQUID_LAUNCHER"] = previous_launcher


def require_vllm_architecture(architecture: str) -> None:
    """Skip native-vLLM E2E cases when the installed build lacks the model."""
    try:
        from vllm.model_executor.models import ModelRegistry

        supported = ModelRegistry.get_supported_archs()
    except (ImportError, AttributeError):
        supported = ()
    if architecture not in supported:
        pytest.skip(
            f"Installed vLLM does not support {architecture}; LFM3 requires "
            "Liquid4All/vllm PRs #123 and #128"
        )


def assert_training_result(
    result, max_eval_loss=5.0, check_loss_trend=True, check_dpo_preference=False
):
    """Verify training completed, produced finite loss, and optionally learning signals.

    Args:
        result: Ray Train Result object.
        max_eval_loss: Upper bound on eval_loss. Random cross-entropy for
            vocab=65536 is ~11.1, so anything above max_eval_loss indicates
            the model didn't learn. Default 5.0 is generous for 1-epoch runs.
        check_loss_trend: Whether to assert loss trends downward. Should be
            False for DPO — DPO loss measures preference margin, not
            cross-entropy, so it often stays flat or fluctuates even when
            the model is learning (eval_rewards/accuracies is the real signal).
        check_dpo_preference: Whether to assert DPO reward accuracy > 0.5 and
            positive reward margins. Use for DPO full fine-tune where the model
            has enough capacity and steps to learn preferences.
    """
    assert result is not None, "Training returned no result"
    metrics = result.metrics
    assert metrics is not None, "No metrics in training result"

    # Training must have run at least 1 epoch
    assert "epoch" in metrics, f"No epoch in metrics: {metrics}"

    # eval_loss must exist, be finite, and show the model learned
    assert "eval_loss" in metrics, f"No eval_loss in metrics: {metrics}"
    eval_loss = metrics["eval_loss"]
    assert math.isfinite(eval_loss), f"eval_loss is not finite: {eval_loss}"
    assert eval_loss < max_eval_loss, (
        f"eval_loss {eval_loss:.4f} >= {max_eval_loss} — model did not learn. "
        f"Random baseline for vocab=65536 is ~11.1"
    )

    # Check for loss trend downward from first and last quarter of training.
    if check_loss_trend:
        loss_history = metrics.get("loss_history", [])
        if len(loss_history) >= 4:
            q = max(1, len(loss_history) // 4)
            early_avg = sum(loss_history[:q]) / q
            late_avg = sum(loss_history[-q:]) / q
            assert late_avg < early_avg, (
                f"Loss did not trend down: "
                f"first quarter avg={early_avg:.4f} → last quarter avg={late_avg:.4f}"
            )

    # DPO-specific -- check for reward margin / acc over the loss trend.
    if check_dpo_preference:
        if "eval_rewards/accuracies" in metrics:
            acc = metrics["eval_rewards/accuracies"]
            assert acc > 0.5, (
                f"DPO eval reward accuracy {acc:.2f} <= 0.5 — "
                f"model is not preferring chosen over rejected"
            )
        if "eval_rewards/margins" in metrics:
            margin = metrics["eval_rewards/margins"]
            assert margin > 0.0, (
                f"DPO eval reward margin {margin:.4f} <= 0 — "
                f"chosen reward is not higher than rejected"
            )

    # train_loss should also be present and finite
    if "train_loss" in metrics:
        assert math.isfinite(metrics["train_loss"]), (
            f"train_loss is not finite: {metrics['train_loss']}"
        )


def assert_grpo_optimization(result, min_steps=4, min_reward_logs=2):
    """Require reward variation and nonzero gradients over several updates.

    Short stochastic GRPO jobs cannot reliably require a monotonic reward
    curve. These checks instead prove that the policy received a non-constant
    learning signal and performed optimizer steps with a positive LR.
    """
    assert result is not None, "Training returned no result"
    metrics = result.metrics
    assert metrics is not None, "No metrics in training result"
    assert metrics.get("epoch", 0) > 0, f"No epoch progress: {metrics}"

    if "train_loss" in metrics:
        assert math.isfinite(metrics["train_loss"]), (
            f"train_loss is not finite: {metrics['train_loss']}"
        )

    histories = {
        key: metrics.get(key, [])
        for key in (
            "reward_history",
            "reward_std_history",
            "grad_norm_history",
            "learning_rate_history",
        )
    }
    minimum_entries = {
        "reward_history": min_reward_logs,
        "reward_std_history": min_reward_logs,
        "grad_norm_history": min_steps,
        "learning_rate_history": min_steps,
    }
    for key, values in histories.items():
        assert len(values) >= minimum_entries[key], f"Too few {key} entries: {values}"
        assert all(math.isfinite(value) for value in values), (
            f"Non-finite {key}: {values}"
        )

    assert any(value > 0 for value in histories["reward_std_history"]), (
        f"Rewards never varied within a generation group: {histories}"
    )
    assert any(value > 0 for value in histories["grad_norm_history"]), (
        f"GRPO produced no nonzero gradients: {histories}"
    )
    assert any(value > 0 for value in histories["learning_rate_history"]), (
        f"GRPO never used a positive learning rate: {histories}"
    )


def assert_eval_callback_logged(result):
    metrics = result.metrics or {}
    benchmark_keys = [key for key in metrics if key.startswith("benchmark/")]
    assert benchmark_keys, f"No benchmark/eval metrics found in result: {metrics}"


def assert_checkpoints_exist(output_dir: pathlib.Path):
    """Verify at least one checkpoint directory exists (original or renamed)."""
    checkpoint_dirs = list(output_dir.rglob("checkpoint-*"))
    renamed_dirs = [
        d
        for d in output_dir.rglob("*")
        if d.is_dir() and re.search(r"-e\d+s\d+-", d.name)
    ]
    assert len(checkpoint_dirs) + len(renamed_dirs) > 0, (
        f"No checkpoint directories found under {output_dir}. "
        f"Contents: {[p.name for p in output_dir.rglob('*') if p.is_dir()]}"
    )


def load_checkpoint_tensor(model_dir: pathlib.Path, name: str) -> torch.Tensor:
    """Load one tensor from an unsharded or sharded safetensors checkpoint."""
    import json

    from safetensors import safe_open

    index_path = model_dir / "model.safetensors.index.json"
    shard = (
        json.loads(index_path.read_text())["weight_map"][name]
        if index_path.exists()
        else "model.safetensors"
    )
    with safe_open(model_dir / shard, framework="pt", device="cpu") as handle:
        return handle.get_tensor(name)
