import os

import pytest
import ray
from ray.exceptions import RayTaskError
from ray.train.torch.config import _TorchBackend

from liquid_finetune.distribution import ray_trainer as ray_trainer_module
from liquid_finetune.distribution.ray_trainer import (
    _ColocatedVLLMTorchBackend,
    ray_trainer,
)


def _ray_error(message: str) -> RayTaskError:
    return RayTaskError(
        "shutdown", message, AssertionError(message), ip="127.0.0.1", pid=1
    )


def test_colocated_vllm_shutdown_tolerates_released_process_group(monkeypatch):
    def fail_shutdown(*args, **kwargs):
        raise _ray_error("Process group cannot be None")

    monkeypatch.setattr(_TorchBackend, "on_shutdown", fail_shutdown)
    _ColocatedVLLMTorchBackend().on_shutdown(None, None)


def test_colocated_vllm_shutdown_preserves_other_worker_failures(monkeypatch):
    error = _ray_error("worker failed")

    def fail_shutdown(*args, **kwargs):
        raise error

    monkeypatch.setattr(_TorchBackend, "on_shutdown", fail_shutdown)
    with pytest.raises(RayTaskError, match="worker failed"):
        _ColocatedVLLMTorchBackend().on_shutdown(None, None)


@pytest.mark.parametrize("fail", [False, True])
def test_ray_trainer_restores_gpu_visibility_and_runtime(monkeypatch, fail):
    original = {
        "CUDA_VISIBLE_DEVICES": None,
        "HIP_VISIBLE_DEVICES": "0,1,2,3",
        "ROCR_VISIBLE_DEVICES": "physical-devices",
    }
    for key, value in original.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)

    stopped = []

    class ServerHandle:
        def stop(self):
            stopped.append(True)

    def run(_job_config, server_handles):
        server_handles.append(ServerHandle())
        os.environ["CUDA_VISIBLE_DEVICES"] = "1,2,3"
        os.environ["HIP_VISIBLE_DEVICES"] = "1,2,3"
        os.environ.pop("ROCR_VISIBLE_DEVICES")
        if fail:
            raise RuntimeError("training failed")
        return "result"

    shutdown = []
    monkeypatch.setattr(ray_trainer_module, "_run_ray_trainer", run)
    monkeypatch.setattr(ray, "shutdown", lambda: shutdown.append(True))

    if fail:
        with pytest.raises(RuntimeError, match="training failed"):
            ray_trainer({})
    else:
        assert ray_trainer({}) == "result"

    assert stopped == [True]
    assert shutdown == [True]
    assert {key: os.environ.get(key) for key in original} == original
