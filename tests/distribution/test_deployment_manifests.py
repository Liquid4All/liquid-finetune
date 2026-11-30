from liquid_finetune.distribution.backends.kuberay import (
    _build_submission_config,
    _generate_rayjob_manifest,
    _submit,
)
from liquid_finetune.distribution.backends.modal import _REPO_ROOT
from liquid_finetune.distribution.backends.slurm import _render_export_block


def test_modal_backend_resolves_repository_files():
    assert (_REPO_ROOT / "pyproject.toml").is_file()
    assert (_REPO_ROOT / "uv.lock").is_file()
    assert (_REPO_ROOT / "rewards").is_dir()


def test_kuberay_manifest_uses_pinned_ray_and_requested_gpu_shape():
    config = {
        "image": "registry/lft:test",
        "worker_replicas": 2,
        "gpus_per_worker": 4,
        "target": "modal:h100",
    }

    manifest = _generate_rayjob_manifest("job", "config", config, "/outputs")
    cluster = manifest["spec"]["rayClusterSpec"]
    worker = cluster["workerGroupSpecs"][0]
    container = worker["template"]["spec"]["containers"][0]

    assert cluster["rayVersion"] == "2.51.1"
    assert worker["replicas"] == 2
    assert worker["rayStartParams"]["num-gpus"] == "4"
    assert container["resources"]["limits"]["nvidia.com/gpu"] == "4"
    assert {item["name"]: item["value"] for item in container["env"]}[
        "LIQUID_TARGET_PROFILE"
    ] == "modal:h100"


def test_kuberay_submission_config_sets_exact_ray_world_size():
    source = {
        "training_type": "sft",
        "training_config": {},
        "kuberay": {
            "worker_replicas": 3,
            "gpus_per_worker": 2,
            "output_dir": "/persistent/output",
        },
    }

    submitted, output_dir = _build_submission_config(source, source["kuberay"])

    assert "kuberay" not in submitted
    assert submitted["ray"]["address"] == "auto"
    assert submitted["ray"]["num_workers"] == 6
    assert submitted["training_config"]["output_dir"] == "/persistent/output"
    assert output_dir == "/persistent/output"


def test_kuberay_submission_creates_configmap_then_rayjob(monkeypatch):
    from kubernetes import client, config

    created = []

    class CoreApi:
        def create_namespaced_config_map(self, *, namespace, body):
            created.append(("configmap", namespace, body))

    class CustomApi:
        def create_namespaced_custom_object(self, **kwargs):
            created.append(("rayjob", kwargs["namespace"], kwargs["body"]))

    monkeypatch.setattr(config, "load_kube_config", lambda: None)
    monkeypatch.setattr(client, "CoreV1Api", CoreApi)
    monkeypatch.setattr(client, "CustomObjectsApi", CustomApi)

    source = {
        "training_type": "sft",
        "training_config": {},
        "kuberay": {
            "image": "registry/lft:test",
            "job_name": "test-job",
            "namespace": "training",
            "worker_replicas": 2,
            "gpus_per_worker": 1,
        },
    }
    _submit(source, source["kuberay"])

    assert [kind for kind, _, _ in created] == ["configmap", "rayjob"]
    assert all(namespace == "training" for _, namespace, _ in created)
    assert created[0][2].data["config.yaml"]
    assert created[1][2]["metadata"]["name"] == "test-job"


def test_slurm_export_block_propagates_named_target():
    rendered = _render_export_block(False, target="slurm:amd-mi300x")

    assert "export LIQUID_TARGET_PROFILE=slurm:amd-mi300x" in rendered
