import os
from types import SimpleNamespace

import pytest
import torch

from liquid_finetune.distribution import ray_runtime


def _usage(*, free: int, total: int | None = None):
    total = total or free
    return SimpleNamespace(total=total, used=total - free, free=free)


def test_select_ray_temp_dir_honors_explicit_override(tmp_path, monkeypatch):
    requested = tmp_path / "ray-runtime"
    monkeypatch.setenv("RAY_TMPDIR", str(requested))

    selected = ray_runtime.select_ray_temp_dir()

    assert selected == str(requested)
    assert requested.is_dir()


def test_rocm_visibility_is_normalized_for_ray_torch(monkeypatch):
    monkeypatch.setattr(ray_runtime, "_is_rocm_torch", lambda: True)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "3,5")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "stale")

    ray_runtime.normalize_visible_devices()

    assert os.environ["HIP_VISIBLE_DEVICES"] == "3,5"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3,5"
    assert "ROCR_VISIBLE_DEVICES" not in os.environ


def test_rocm_worker_assignment_overrides_parent_cuda_visibility(monkeypatch):
    monkeypatch.setattr(ray_runtime, "_is_rocm_torch", lambda: True)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "5")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3,4,5")

    ray_runtime.normalize_visible_devices()

    assert os.environ["HIP_VISIBLE_DEVICES"] == "5"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5"


def test_ray_runtime_env_does_not_override_worker_gpu_assignment(tmp_path, monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "3,5")

    env = ray_runtime.get_ray_env_vars(str(tmp_path))

    assert "HIP_VISIBLE_DEVICES" not in env


def test_ray_torch_context_normalizes_before_selecting_device(monkeypatch):
    import ray.train.torch

    from liquid_finetune.distribution import ray_trainer

    calls = []
    monkeypatch.setattr(
        ray_trainer, "normalize_visible_devices", lambda: calls.append("normalize")
    )
    monkeypatch.setattr(
        ray_trainer,
        "patch_ray_rocm_torch_device_helpers",
        lambda: calls.append("patch"),
    )
    monkeypatch.setattr(ray_trainer.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        ray.train.torch,
        "get_device",
        lambda: calls.append("get_device") or torch.device("cuda:0"),
    )
    monkeypatch.setattr(
        ray_trainer.cuda,
        "set_device",
        lambda device: calls.append(f"set_device:{device}"),
    )

    with ray_trainer.AcceleratorSafeTorchContext():
        pass

    assert calls == ["normalize", "patch", "get_device", "set_device:cuda:0"]


def test_select_ray_temp_dir_scopes_slurm_temp_to_tmpdir(tmp_path, monkeypatch):
    monkeypatch.delenv("RAY_TMPDIR", raising=False)
    monkeypatch.setenv("SLURM_JOB_ID", "1234.test")
    monkeypatch.setenv("TMPDIR", str(tmp_path))

    selected = ray_runtime.select_ray_temp_dir()

    assert selected == str(tmp_path / "r1234test")
    assert (tmp_path / "r1234test").is_dir()


def test_select_object_spilling_dir_is_under_ray_temp_dir(tmp_path):
    spill_dir = ray_runtime.select_object_spilling_dir(str(tmp_path / "ray"))

    assert spill_dir == str(tmp_path / "ray" / "spill")
    assert (tmp_path / "ray" / "spill").is_dir()


def test_object_store_size_scales_with_available_memory_and_shm(monkeypatch):
    monkeypatch.delenv("LIQUID_RAY_OBJECT_STORE_MEMORY", raising=False)
    monkeypatch.setattr(
        ray_runtime.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=4 * 1024**3),
    )
    monkeypatch.setattr(
        ray_runtime.shutil,
        "disk_usage",
        lambda path: (
            _usage(free=4 * 1024**3) if path == "/dev/shm" else _usage(free=8 * 1024**3)
        ),
    )

    assert ray_runtime.resolve_local_object_store_memory() == int(4 * 1024**3 * 0.10)


def test_object_store_size_uses_tmp_when_shm_is_too_small(tmp_path, monkeypatch):
    monkeypatch.delenv("LIQUID_RAY_OBJECT_STORE_MEMORY", raising=False)
    monkeypatch.delenv("RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE", raising=False)
    monkeypatch.setattr(
        ray_runtime.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=64 * 1024**3),
    )

    def disk_usage(path):
        if path == "/dev/shm":
            return _usage(free=64 * 1024**2)
        return _usage(free=2 * 1024**3)

    monkeypatch.setattr(ray_runtime.shutil, "disk_usage", disk_usage)

    size = ray_runtime.resolve_local_object_store_memory(str(tmp_path))

    assert size == 1 * 1024**3
    assert os.environ.get("RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE") == "1"


def test_object_store_size_does_not_use_old_large_fixed_fallback(monkeypatch, tmp_path):
    monkeypatch.delenv("LIQUID_RAY_OBJECT_STORE_MEMORY", raising=False)
    monkeypatch.setattr(
        ray_runtime.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=128 * 1024**3),
    )
    monkeypatch.setattr(
        ray_runtime.shutil,
        "disk_usage",
        lambda path: (
            _usage(free=64 * 1024**2)
            if path == "/dev/shm"
            else _usage(free=512 * 1024**2)
        ),
    )

    size = ray_runtime.resolve_local_object_store_memory(str(tmp_path))

    assert size == int(512 * 1024**2 * 0.8)
    assert size < 2 * 1024**3


def test_object_store_memory_can_be_explicitly_overridden(monkeypatch):
    configured = 256 * 1024**2
    monkeypatch.setenv("LIQUID_RAY_OBJECT_STORE_MEMORY", str(configured))

    assert ray_runtime.resolve_local_object_store_memory() == configured


@pytest.mark.parametrize("value", ["not-a-size", "1"])
def test_object_store_memory_override_is_validated(monkeypatch, value):
    monkeypatch.setenv("LIQUID_RAY_OBJECT_STORE_MEMORY", value)

    with pytest.raises(ValueError, match="LIQUID_RAY_OBJECT_STORE_MEMORY"):
        ray_runtime.resolve_local_object_store_memory()


def test_training_visibility_updates_cuda_and_rocm(monkeypatch):
    monkeypatch.setattr(ray_runtime, "_is_rocm_torch", lambda: True)

    ray_runtime.set_training_visible_devices("1,2,3")

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1,2,3"
    assert os.environ["HIP_VISIBLE_DEVICES"] == "1,2,3"


def test_training_visibility_does_not_create_hip_mask_on_cuda(monkeypatch):
    monkeypatch.setattr(ray_runtime, "_is_rocm_torch", lambda: False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)

    ray_runtime.set_training_visible_devices("1,2,3")

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1,2,3"
    assert "HIP_VISIBLE_DEVICES" not in os.environ


def test_worker_setup_uses_a_process_scoped_triton_cache(tmp_path, monkeypatch):
    cache_root = tmp_path / "triton"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_root))
    monkeypatch.setattr(ray_runtime, "normalize_uv_project_path", lambda: None)
    monkeypatch.setattr(ray_runtime, "normalize_visible_devices", lambda: None)
    monkeypatch.setattr(
        ray_runtime, "patch_ray_rocm_torch_device_helpers", lambda: None
    )

    ray_runtime.worker_process_setup_hook()

    expected = cache_root / str(os.getpid())
    assert os.environ["TRITON_CACHE_DIR"] == str(expected)
    assert expected.is_dir()
