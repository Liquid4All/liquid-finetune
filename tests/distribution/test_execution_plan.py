import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

from liquid_finetune.config.job_config import JobConfig
from liquid_finetune.distribution.plan import (
    ExecutionPlan,
    probe_runtime,
    resolve_execution,
    validate_runtime_profile,
    write_run_manifest,
)
from liquid_finetune.distribution.parallelism import mesh_shape
from liquid_finetune.distribution.runtime import (
    build_worker_config,
    local_runtime,
    resolve_dataset_type,
    resolve_worker_plan,
)
from liquid_finetune.training import TRAINING_OBJECTIVES


pytestmark = pytest.mark.configs


def _job(training_type="sft", **overrides):
    job = {
        "training_type": training_type,
        "training_config": {"bf16": True},
    }
    job.update(overrides)
    return job


def _runtime(family="cuda", count=1, **features):
    return {
        "accelerator_family": family,
        "accelerator_count": count,
        "supported_dtypes": ["float32", "float16", "bfloat16"],
        "features": features,
    }


def test_single_gpu_resolves_to_final_local_plan():
    plan = resolve_execution(_job(), _runtime())

    assert plan.launcher == "local"
    assert plan.world_size == 1
    assert plan.data_parallel_size == 1
    assert plan.is_final


def test_multi_gpu_resolves_to_ray_and_preserves_topology():
    plan = resolve_execution(
        _job(ray_config={"num_workers": 8}),
        _runtime(count=8, flash_attention_2=True),
    )

    assert plan.launcher == "ray"
    assert plan.world_size == 8
    assert plan.data_parallel_size == 8
    assert plan.attention == "flash_attention_2"


def test_vlm_keeps_sdpa_when_dense_models_use_flash_attention():
    plan = resolve_execution(
        _job("vlm_sft"),
        _runtime(flash_attention_2=True),
    )

    assert plan.attention == "sdpa"


def test_rocm_dense_model_can_use_flash_attention():
    plan = resolve_execution(_job(), _runtime(family="rocm", flash_attention_2=True))

    assert plan.attention == "flash_attention_2"


def test_rocm_vlm_sft_uses_flash_attention_only_for_text():
    plan = resolve_execution(
        _job("vlm_sft"),
        _runtime(family="rocm", flash_attention_2=True),
    )

    assert plan.attention == "text:flash_attention_2,vision:sdpa"


def test_rocm_vlm_dpo_stays_on_sdpa():
    plan = resolve_execution(
        _job("vlm_dpo"),
        _runtime(family="rocm", flash_attention_2=True),
    )

    assert plan.attention == "sdpa"


def test_moe_parallelism_is_derived_once():
    plan = resolve_execution(
        _job(
            "moe_sft",
            training_config={
                "bf16": True,
                "moe_training": {"expert_parallel_size": 4},
            },
            ray_config={"num_workers": 8},
        ),
        _runtime(family="rocm", count=8),
    )

    assert plan.expert_parallel_size == 4
    assert plan.data_parallel_size == 2
    assert plan.kernels == ("grouped_mm",)
    assert mesh_shape(plan) == ((2, 4), ("dp", "ep"))


def test_generic_sft_config_detects_moe_model_capabilities():
    plan = resolve_execution(
        _job("sft", model_name="LiquidAI/LFM2-8B-A1B"),
        _runtime(family="rocm"),
    )

    assert plan.kernels == ("grouped_mm",)


def test_auxiliary_service_uses_ray_on_one_gpu():
    plan = resolve_execution(
        _job("grpo", training_config={"vllm_mode": "server"}),
        _runtime(),
    )

    assert plan.launcher == "ray"


def test_target_plan_is_provisional_until_allocation():
    plan = resolve_execution(_job(), target="modal:h100")

    assert plan.device == "cuda"
    assert not plan.is_final
    assert plan.unresolved == ("runtime", "kernel_availability")


@pytest.mark.parametrize(
    ("target", "accelerator"),
    [
        ("modal:a100", "NVIDIA A100-SXM4-80GB"),
        ("modal:l40s", "NVIDIA L40S"),
        ("modal:b200", "NVIDIA B200"),
    ],
)
def test_modal_target_profiles_validate_supported_accelerators(target, accelerator):
    runtime = _runtime()
    runtime["accelerators"] = [{"name": accelerator}]

    assert validate_runtime_profile(runtime, target) == []


@pytest.mark.parametrize("identity", ["AMD Instinct MI325X OAM", "gfx942"])
def test_mi325x_target_profile_validates_name_and_architecture(identity):
    runtime = _runtime(family="rocm")
    runtime["accelerators"] = [{"name": identity, "architecture": identity}]

    assert validate_runtime_profile(runtime, "slurm:amd-mi325x") == []


def test_plan_expands_training_defaults_without_materializing_the_job():
    config = JobConfig.model_validate(
        {
            "model_name": "LFM2-1.2B",
            "training_type": "sft",
            "dataset": {"path": "unused.jsonl", "type": "sft"},
        }
    )

    plan = resolve_execution(config, target="modal:h100")

    assert plan.dtype == "bfloat16"
    assert plan.world_size == 1
    assert plan.launcher == "local"


@pytest.mark.parametrize(
    ("placement", "target", "world_size"),
    [
        (
            {"slurm": {"nodes": 2, "ntasks_per_node": 1, "gpus_per_task": 4}},
            "slurm:amd-mi300x",
            8,
        ),
        ({"modal": {"gpu": "H100:4"}}, "modal:h100", 4),
    ],
)
def test_provisional_plan_uses_explicit_deployment_resources(
    placement, target, world_size
):
    plan = resolve_execution(_job(**placement), target=target)

    assert plan.world_size == world_size
    assert plan.launcher == "ray"


def test_provisional_plan_uses_kuberay_resources():
    plan = resolve_execution(_job(kuberay={"worker_replicas": 2, "gpus_per_worker": 4}))

    assert plan.world_size == 8
    assert plan.launcher == "ray"


def test_invalid_parallel_topology_is_rejected():
    with pytest.raises(ValueError, match="must be divisible"):
        resolve_execution(
            _job(
                "moe_sft",
                training_config={"moe_training": {"expert_parallel_size": 4}},
                ray_config={"num_workers": 2},
            ),
            _runtime(count=2),
        )


@pytest.mark.parametrize("field", ["tensor_parallel_size", "context_parallel_size"])
def test_unimplemented_training_parallelism_fails_before_model_loading(field):
    with pytest.raises(ValueError, match=f"{field} > 1 is not implemented"):
        resolve_execution(
            _job(training_config={field: 2}, ray_config={"num_workers": 2}),
            _runtime(count=2),
        )


def test_target_profile_rejects_wrong_accelerator_family():
    errors = validate_runtime_profile(
        _runtime(family="rocm"),
        "modal:h100",
    )

    assert errors == ["accelerator family is rocm, expected cuda"]


def test_target_profile_rejects_wrong_cuda_accelerator():
    runtime = {
        **_runtime(),
        "accelerators": [{"name": "NVIDIA L40S", "architecture": None}],
    }

    errors = validate_runtime_profile(runtime, "modal:h100")

    assert errors == [
        "accelerator is ['NVIDIA L40S'], expected one of ['H100', 'H200']"
    ]


def test_target_profile_rejects_drift_from_locked_core_environment():
    runtime = {
        **_runtime(),
        "torch": "2.11.0+cu130",
        "packages": {
            "transformers": "0.0.1",
            "trl": "1.9.0",
            "ray": "2.51.1",
        },
    }

    errors = validate_runtime_profile(runtime, "modal:h100")

    assert errors == ["transformers is 0.0.1, expected 5.21.0 from train-cuda"]


@pytest.mark.parametrize(
    ("training_config", "feature", "message"),
    [
        ({"use_liger_kernel": True}, "liger", "Liger is unavailable"),
        (
            {"use_vllm": True},
            "vllm",
            "requires vLLM, but it is unavailable",
        ),
    ],
)
def test_requested_runtime_capability_fails_during_planning(
    training_config, feature, message
):
    training_type = "grpo" if feature == "vllm" else "sft"
    with pytest.raises(ValueError, match=message):
        resolve_execution(
            _job(training_type, training_config=training_config),
            _runtime(**{feature: False}),
        )


def test_plan_round_trip_is_stable():
    original = resolve_execution(_job(), _runtime())

    assert ExecutionPlan.from_dict(original.to_dict()) == original


def test_run_manifest_records_reproducibility_inputs(tmp_path):
    config = _job(
        model_name="model",
        dataset={"path": "dataset", "type": "sft", "revision": "abc"},
    )
    plan = resolve_execution(config, _runtime())

    path = write_run_manifest(
        tmp_path,
        plan=plan,
        runtime_info=_runtime(),
        original_config=config,
    )
    manifest = json.loads(path.read_text())

    assert manifest["execution_plan"]["final"] is True
    assert manifest["config"]["model_name"] == "model"
    assert manifest["dataset_fingerprint"]
    assert "git_sha" in manifest


def test_local_runtime_preparation_is_identity():
    runtime = local_runtime()
    marker = object()

    assert runtime.rank == 0
    assert runtime.world_size == 1
    assert runtime.prepare_trainer(marker) is marker


def test_worker_config_normalizes_model_variants_once():
    config = build_worker_config(
        {
            "training_type": "vlm_dpo",
            "model_name": "model",
            "dataset": object(),
        },
        {"output_dir": "run"},
        "vlm_dpo",
    )

    assert config["training_type"] == "dpo"
    assert config["dataset_type"] == "vlm_dpo"
    assert config["train_config"] == {"output_dir": "run"}


def test_worker_plan_replans_when_runtime_world_size_changes():
    job = _job(ray_config={"num_workers": 4})
    provisional = resolve_execution(job, target="modal:h100")

    plan = resolve_worker_plan(
        job,
        job["training_config"],
        world_size=2,
        execution_plan=provisional,
    )

    assert plan.world_size == 2
    assert plan.target == "modal:h100"


def test_dataset_type_prefers_materialized_loader_metadata():
    job = {
        "training_type": "sft",
        "dataset_type": "sft",
        "dataset": type("Dataset", (), {"dataset_type": "vlm_sft"})(),
    }

    assert resolve_dataset_type(job) == "vlm_sft"


def test_runtime_probe_is_yaml_serializable():
    import yaml

    yaml.safe_dump(probe_runtime())


def test_every_training_type_uses_context_entrypoint():
    training_dir = Path(__file__).parents[2] / "src/liquid_finetune/training"
    for objective in TRAINING_OBJECTIVES:
        tree = ast.parse((training_dir / f"{objective}.py").read_text())
        entrypoints = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "train"
        ]
        assert len(entrypoints) == 1
        assert [argument.arg for argument in entrypoints[0].args.args] == ["context"]


def test_objective_modules_do_not_import_deployment_backends():
    training_dir = Path(__file__).parents[2] / "src/liquid_finetune/training"
    banned = ("ray", "modal", "slurm")
    violations = []
    for objective in TRAINING_OBJECTIVES:
        path = training_dir / f"{objective}.py"
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if name in banned or name.startswith(
                    tuple(f"{item}." for item in banned)
                ):
                    violations.append(f"{path.name}:{node.lineno}:{name}")
    assert violations == []


def test_objective_modules_do_not_import_runtime_modules():
    training_dir = Path(__file__).parents[2] / "src/liquid_finetune/training"
    violations = []
    for objective in TRAINING_OBJECTIVES:
        path = training_dir / f"{objective}.py"
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            if node.module.startswith("liquid_finetune.distribution"):
                violations.append(f"{path.name}:{node.lineno}:{node.module}")
    assert violations == []


def test_direct_runtime_import_does_not_import_ray():
    script = """
import sys
import liquid_finetune.distribution.runtime
import liquid_finetune.training
assert not any(name == 'ray' or name.startswith('ray.') for name in sys.modules)
"""

    subprocess.run([sys.executable, "-c", script], check=True)
