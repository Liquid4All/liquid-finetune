import pytest

from liquid_finetune.distribution.plan import resolve_execution


pytestmark = pytest.mark.configs


def _job(training_type="grpo", *, vllm_mode="colocate", **overrides):
    job = {
        "training_type": training_type,
        "model_name": "LFM2-1.2B",
        "training_config": {"vllm_mode": vllm_mode},
    }
    job.update(overrides)
    return job


RUNTIME = {
    "accelerator_family": "cuda",
    "accelerator_count": 1,
    "supported_dtypes": ["float32", "float16", "bfloat16"],
    "features": {},
}


@pytest.mark.parametrize("training_type", ["grpo", "vlm_grpo"])
def test_grpo_uses_local_path_only_for_one_gpu_colocate(training_type):
    assert resolve_execution(_job(training_type), RUNTIME).launcher == "local"
    assert (
        resolve_execution(_job(training_type, vllm_mode="server"), RUNTIME).launcher
        == "ray"
    )
    assert (
        resolve_execution(
            _job(training_type, grpo_rollout={"tensor_parallel_size": 2}),
            RUNTIME,
        ).launcher
        == "ray"
    )


def test_grpo_respects_explicit_ray_dispatch(monkeypatch):
    monkeypatch.setenv("LIQUID_LAUNCHER", "ray")
    assert resolve_execution(_job(), RUNTIME).launcher == "ray"


def test_grpo_respects_ray_worker_count(monkeypatch):
    monkeypatch.setenv("LIQUID_NUM_WORKERS", "2")
    runtime = {**RUNTIME, "accelerator_count": 2}
    assert resolve_execution(_job(), runtime).launcher == "ray"


@pytest.mark.parametrize(
    "training_type",
    ["sft", "dpo", "kto", "embedding", "colbert", "vlm_sft", "vlm_dpo"],
)
def test_all_synchronous_training_types_use_direct_one_gpu_path(training_type):
    assert resolve_execution(_job(training_type), RUNTIME).launcher == "local"


@pytest.mark.parametrize("training_type", ["moe_sft", "moe_dpo"])
def test_moe_training_uses_direct_path_without_expert_parallelism(training_type):
    assert (
        resolve_execution(
            _job(
                training_type,
                model_name="LFM2-8B-A1B",
                training_config={"moe_training": {"expert_parallel_size": 1}},
            ),
            RUNTIME,
        ).launcher
        == "local"
    )


def test_expert_parallelism_requires_distributed_runtime():
    with pytest.raises(ValueError, match="must be divisible"):
        resolve_execution(
            _job(
                "moe_sft",
                model_name="LFM2-8B-A1B",
                training_config={"moe_training": {"expert_parallel_size": 2}},
            ),
            RUNTIME,
        )
