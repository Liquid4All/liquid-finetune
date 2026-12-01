import os
import pathlib
import subprocess
import sys

import modal

ROOT = pathlib.Path("/app")
if not (ROOT / "pyproject.toml").is_file():
    ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from liquid_finetune.distribution.backends.modal import _build_image  # noqa: E402


app = modal.App("lft-modernization-e2e")
image = (
    _build_image({})
    .pip_install("pytest>=9.0,<10")
    .add_local_dir(
        str(ROOT / "tests"),
        remote_path="/app/tests",
        copy=True,
        ignore=["**/__pycache__/**", "**/*.pyc"],
    )
)
cache = modal.Volume.from_name("liger-lfm2-hf-cache")
secret = modal.Secret.from_name("huggingface-secret")
LOCAL_TEST_FILES = (
    "tests/e2e/test_dense_e2e.py",
    "tests/e2e/test_grpo_e2e.py",
    "tests/e2e/test_kto_e2e.py",
    "tests/e2e/test_moe_e2e.py",
    "tests/e2e/test_retrieval_e2e.py",
    "tests/e2e/test_vlm_e2e.py",
    "tests/e2e/test_vlm_grpo_e2e.py",
)
FOCUSED_TESTS = {
    "checkpoint_resume": (
        "tests/e2e/test_dense_e2e.py::TestDenseSFTLoRA::test_checkpoint_resume_matches_uninterrupted",
    ),
    "grpo_server": (
        "tests/e2e/test_grpo_e2e.py::TestDenseGRPO::test_server_mode_uses_shared_engine_lifecycle",
    ),
    "vlm_dpo": (
        "tests/e2e/test_vlm_e2e.py::TestVLMDPOLoRA::test_training_completes_and_learns",
    ),
    "moe_parallel": ("tests/e2e/test_moe_e2e.py::TestMoEExpertParallel",),
    "lfm3_sft": (
        "tests/e2e/test_dense_e2e.py::TestLFM3::test_sft_training_completes_and_checkpoints[e2e_sft_lora.yaml]",
    ),
}
HARDWARE_SMOKE = (
    "tests/e2e/test_dense_e2e.py::TestDenseSFTLoRA::test_local_single_gpu_training",
)


def _environment(mode: str, target: str = "modal:h100") -> dict[str, str]:
    return {
        **os.environ,
        "HF_HOME": "/cache/huggingface",
        "LIQUID_E2E_MODE": mode,
        "LIQUID_E2E_PLATFORM": "modal",
        "LIQUID_LAUNCHER": mode,
        "LIQUID_TARGET_PROFILE": target,
        "OUTPUT_DIR": f"/app/.test-results/e2e/{mode}",
        "PYTHONPATH": "/app/src",
        "RAY_DATA_DISABLE_PROGRESS_BARS": "1",
        "TRITON_CACHE_DIR": "/cache/triton/h100",
    }


@app.function(
    image=image,
    gpu="H100",
    timeout=6 * 60 * 60,
    volumes={"/cache": cache},
    secrets=[secret],
)
def local(test_files: tuple[str, ...] = LOCAL_TEST_FILES) -> None:
    _run_local_tests(test_files, "modal:h100")


def _run_local_tests(test_files: tuple[str, ...], target: str) -> None:
    for test_file in test_files:
        subprocess.run(
            [sys.executable, "-m", "pytest", test_file],
            cwd="/app",
            env=_environment("local", target),
            check=True,
        )


@app.function(
    image=image,
    gpu="A100",
    timeout=2 * 60 * 60,
    volumes={"/cache": cache},
    secrets=[secret],
)
def a100(test_files: tuple[str, ...] = HARDWARE_SMOKE) -> None:
    _run_local_tests(test_files, "modal:a100")


@app.function(
    image=image,
    gpu="L40S",
    timeout=2 * 60 * 60,
    volumes={"/cache": cache},
    secrets=[secret],
)
def l40s(test_files: tuple[str, ...] = HARDWARE_SMOKE) -> None:
    _run_local_tests(test_files, "modal:l40s")


@app.function(
    image=image,
    gpu="B200",
    timeout=2 * 60 * 60,
    volumes={"/cache": cache},
    secrets=[secret],
)
def b200(test_files: tuple[str, ...] = HARDWARE_SMOKE) -> None:
    _run_local_tests(test_files, "modal:b200")


@app.function(
    image=image,
    gpu="H100:4",
    timeout=6 * 60 * 60,
    volumes={"/cache": cache},
    secrets=[secret],
)
def ray(test_files: tuple[str, ...] = LOCAL_TEST_FILES) -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *test_files,
            "--dense",
            "--moe",
            "--vlm",
            "--retrieval",
        ],
        cwd="/app",
        env=_environment("ray"),
        check=True,
    )


@app.local_entrypoint()
def submit(mode: str = "local", target: str = "all") -> None:
    hardware_smoke = mode in {"a100", "l40s", "b200"}
    function = {
        "local": local,
        "ray": ray,
        "a100": a100,
        "l40s": l40s,
        "b200": b200,
    }.get(mode)
    if function is None:
        raise ValueError("mode must be local, ray, a100, l40s, or b200")
    selected = (
        HARDWARE_SMOKE
        if hardware_smoke and target == "all"
        else (
            FOCUSED_TESTS.get(target)
            or tuple(
                path for path in LOCAL_TEST_FILES if target == "all" or target in path
            )
        )
    )
    if not selected:
        raise ValueError(f"unknown target: {target}")
    function.remote(selected)
