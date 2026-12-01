import os

import pytest
from ray.exceptions import RayTaskError
from ray.train.torch.config import _TorchBackend

import liquid_finetune.distribution.ray_trainer as ray_trainer_module
from liquid_finetune.distribution.ray_trainer import _ColocatedVLLMTorchBackend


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


@pytest.mark.parametrize("fails", [False, True])
def test_ray_trainer_restores_accelerator_visibility(monkeypatch, fails):
    stopped = []
    ray_shutdown = []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0,1,2,3")

    class Handle:
        def stop(self):
            stopped.append(True)

    def run(job_config, execution_plan, server_handles):
        server_handles.append(Handle())
        for name in (
            "CUDA_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
        ):
            os.environ[name] = "3"
        if fails:
            raise RuntimeError("failed")
        return "result"

    monkeypatch.setattr(ray_trainer_module, "_ray_trainer", run)
    monkeypatch.setattr(
        ray_trainer_module.ray, "shutdown", lambda: ray_shutdown.append(True)
    )
    if fails:
        with pytest.raises(RuntimeError, match="failed"):
            ray_trainer_module.ray_trainer({})
    else:
        assert ray_trainer_module.ray_trainer({}) == "result"

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
    assert "HIP_VISIBLE_DEVICES" not in os.environ
    assert os.environ["ROCR_VISIBLE_DEVICES"] == "0,1,2,3"
    assert stopped == [True]
    assert ray_shutdown == [True]
