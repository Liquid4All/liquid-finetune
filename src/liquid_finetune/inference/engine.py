from __future__ import annotations

import importlib.util
import os
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

from liquid_finetune.inference.client import (
    OpenAICompatibleBackend,
    TRLGenerationBackend,
)
from liquid_finetune.inference.types import EngineHandle

_DISTRIBUTED_RANK_ENV_VARS = {
    "LOCAL_RANK",
    "RANK",
    "WORLD_SIZE",
    "MASTER_ADDR",
    "MASTER_PORT",
    "GROUP_RANK",
    "ROLE_RANK",
    "ROLE_WORLD_SIZE",
}


def build_vllm_command(model: str, config: Mapping[str, Any]) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--host",
        str(config.get("host", "127.0.0.1")),
        "--port",
        str(config.get("port", 8000)),
        "--tensor-parallel-size",
        str(config.get("tensor_parallel_size", 1)),
        "--dtype",
        str(config.get("dtype", "bfloat16")),
        "--gpu-memory-utilization",
        str(config.get("gpu_memory_utilization", 0.9)),
    ]
    if config.get("max_model_len") is not None:
        command.extend(["--max-model-len", str(config["max_model_len"])])
    if config.get("quantization"):
        command.extend(["--quantization", str(config["quantization"])])
    if config.get("revision"):
        command.extend(["--revision", str(config["revision"])])
    if config.get("model_id"):
        command.extend(["--served-model-name", str(config["model_id"])])
    command.extend(config.get("server_args", ()))
    return command


def build_sglang_command(model: str, config: Mapping[str, Any]) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model,
        "--host",
        str(config.get("host", "127.0.0.1")),
        "--port",
        str(config.get("port", 8000)),
        "--tp-size",
        str(config.get("tensor_parallel_size", 1)),
        "--dtype",
        str(config.get("dtype", "bfloat16")),
        "--mem-fraction-static",
        str(config.get("gpu_memory_utilization", 0.9)),
    ]
    if config.get("max_model_len") is not None:
        command.extend(["--context-length", str(config["max_model_len"])])
    if config.get("quantization"):
        command.extend(["--quantization", str(config["quantization"])])
    if config.get("revision"):
        command.extend(["--revision", str(config["revision"])])
    command.extend(config.get("server_args", ()))
    return command


def build_trl_vllm_command(model: str, config: Mapping[str, Any]) -> list[str]:
    executable = shutil.which("trl")
    if executable is None:
        raise ImportError(
            "Managed TRL generation requires the `trl` executable in PATH"
        )
    command = [
        executable,
        "vllm-serve",
        "--model",
        model,
        "--host",
        str(config.get("host", "127.0.0.1")),
        "--port",
        str(config.get("port", 8000)),
        "--tensor_parallel_size",
        str(config.get("tensor_parallel_size", 1)),
        "--dtype",
        str(config.get("dtype", "bfloat16")),
        "--gpu_memory_utilization",
        str(config.get("gpu_memory_utilization", 0.9)),
    ]
    if config.get("trust_remote_code"):
        command.extend(["--trust_remote_code", "true"])
    if config.get("max_model_len") is not None:
        command.extend(["--max_model_len", str(config["max_model_len"])])
    command.extend(config.get("server_args", ()))
    return command


def build_llama_server_command(
    *,
    server_binary: str,
    model_path: str,
    host: str,
    port: int,
    n_gpu_layers: int,
    model_id: str,
    mmproj: str | None = None,
    server_args: list[str] | None = None,
) -> list[str]:
    command = [
        server_binary,
        "--model",
        model_path,
        "--host",
        host,
        "--port",
        str(port),
        "--n-gpu-layers",
        str(n_gpu_layers),
        "--alias",
        model_id,
    ]
    if mmproj:
        command.extend(["--mmproj", mmproj])
    command.extend(server_args or [])
    return command


class LlamaCppServerBackend(OpenAICompatibleBackend):
    name = "llama-cpp-server"

    def __init__(
        self,
        model_path: str,
        *,
        base_url: str | None = None,
        model_id: str | None = None,
        server_binary: str = "llama-server",
        host: str = "127.0.0.1",
        port: int = 8080,
        n_gpu_layers: int = 999,
        mmproj: str | None = None,
        server_args: list[str] | None = None,
        startup_timeout: float = 300.0,
        request_timeout: float = 600.0,
        log_path: str | None = None,
    ):
        self.process: subprocess.Popen | None = None
        self._log_handle = None
        resolved_model_id = model_id or Path(model_path).stem
        super().__init__(
            base_url or f"http://{host}:{port}",
            resolved_model_id,
            timeout=request_timeout,
        )
        if base_url:
            return

        model = Path(model_path).expanduser()
        if not model.is_file():
            self.close()
            raise FileNotFoundError(f"GGUF model not found: {model}")
        if mmproj and not Path(mmproj).expanduser().is_file():
            self.close()
            raise FileNotFoundError(f"GGUF multimodal projector not found: {mmproj}")

        binary = shutil.which(server_binary)
        if binary is None:
            candidate = Path(server_binary).expanduser()
            if not candidate.is_file():
                self.close()
                raise FileNotFoundError(
                    f"llama-server not found: {server_binary}. Build llama.cpp "
                    "with -DGGML_HIP=ON or set backend.server_binary."
                )
            binary = str(candidate)

        output = subprocess.DEVNULL
        if log_path:
            path = Path(log_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            self._log_handle = path.open("a", encoding="utf-8")
            output = self._log_handle
        self.process = subprocess.Popen(
            build_llama_server_command(
                server_binary=binary,
                model_path=str(model),
                host=host,
                port=port,
                n_gpu_layers=n_gpu_layers,
                model_id=resolved_model_id,
                mmproj=mmproj,
                server_args=server_args,
            ),
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            self._wait_until_ready(startup_timeout)
        except Exception:
            self.close()
            raise

    def _wait_until_ready(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        last_error = None
        while time.monotonic() < deadline:
            if self.process is not None and self.process.poll() is not None:
                raise RuntimeError(
                    "llama-server exited during startup with code "
                    f"{self.process.returncode}"
                )
            try:
                response = self.session.get(
                    f"{self.base_url}/health", timeout=min(5.0, timeout)
                )
                if response.ok:
                    return
            except Exception as exc:
                last_error = exc
            time.sleep(0.25)
        detail = f": {last_error}" if last_error else ""
        raise TimeoutError(f"llama-server did not become healthy in {timeout}s{detail}")

    def close(self) -> None:
        super().close()
        if self.process is not None:
            _stop_process(self.process)
        if self._log_handle is not None:
            self._log_handle.close()


def launch_engine(
    model: str,
    config: Any,
    *,
    placement: str = "local",
    visible_devices: list[int | str] | None = None,
    modality: str = "text",
) -> EngineHandle:
    cfg = _config_dict(config)
    backend = str(cfg.get("type", "hf"))
    base_url = cfg.get("base_url")

    if backend == "trl" and cfg.get("tokenizer") is None:
        raise ValueError("Managed TRL generation requires a tokenizer")

    if base_url or backend in {"openai", "litellm", "openrouter"}:
        return _external_engine(model, cfg, modality=modality)
    if backend == "hf":
        if placement != "local":
            raise ValueError("HF in-process inference only supports local placement")
        from liquid_finetune.inference.hf import create_hf_backend

        client, _ = create_hf_backend(
            model,
            modality=modality,
            model_config=cfg.get("model_config"),
            revision=cfg.get("revision"),
        )
        return EngineHandle(
            backend=backend,
            model=model,
            base_url=None,
            client=client,
            capabilities=frozenset(
                {"text", "chat", "logprobs", "sampling"}
                | ({"vlm"} if modality == "vlm" else set())
            ),
        )
    if placement == "ray":
        # Ray's ROCm resource manager rejects Slurm's ROCR_VISIBLE_DEVICES.
        # Normalize visibility before importing Ray in the actor launcher.
        from liquid_finetune.distribution.ray_runtime import normalize_visible_devices

        normalize_visible_devices()
        return _launch_ray_engine(model, cfg, visible_devices, modality=modality)
    if placement != "local":
        raise ValueError(f"Unsupported engine placement: {placement}")
    if backend == "llama_cpp":
        client = LlamaCppServerBackend(
            model_path=model,
            model_id=cfg.get("model_id"),
            server_binary=str(cfg.get("server_binary", "llama-server")),
            host=str(cfg.get("host", "127.0.0.1")),
            port=int(cfg.get("port", 8080)),
            n_gpu_layers=int(cfg.get("n_gpu_layers", 999)),
            mmproj=cfg.get("mmproj"),
            server_args=list(cfg.get("server_args", ())),
            startup_timeout=float(cfg.get("startup_timeout", 300.0)),
            request_timeout=float(cfg.get("request_timeout", 600.0)),
            log_path=cfg.get("log_path"),
        )
        return EngineHandle(
            backend=backend,
            model=model,
            base_url=client.base_url,
            client=client,
            capabilities=frozenset(
                {"text", "chat", "sampling"} | ({"vlm"} if modality == "vlm" else set())
            ),
        )
    if backend not in {"vllm", "sglang", "trl"}:
        raise ValueError(
            f"Managed engine requires vllm, sglang, trl, or llama_cpp; got {backend!r}"
        )
    if backend != "trl":
        _require_managed_backend(backend)

    if backend == "vllm":
        command = build_vllm_command(model, cfg)
    elif backend == "sglang":
        command = build_sglang_command(model, cfg)
    else:
        command = build_trl_vllm_command(model, cfg)
    host = str(cfg.get("host", "127.0.0.1"))
    port = int(cfg.get("port", 8000))
    public_host = "127.0.0.1" if host in {"", "0.0.0.0"} else host
    base_url = f"http://{public_host}:{port}"
    env = _engine_environment(visible_devices)

    output = subprocess.DEVNULL
    log_handle = None
    if cfg.get("log_path"):
        log_path = Path(cfg["log_path"]).expanduser()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = log_path.open("a", encoding="utf-8")
        output = log_handle
    process = subprocess.Popen(
        command,
        env=env,
        stdout=output,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    if log_handle is not None:
        log_handle.close()
    try:
        _wait_for_health(
            base_url,
            process,
            timeout=float(cfg.get("startup_timeout", 300.0)),
        )
    except Exception:
        _stop_process(process)
        raise

    if backend == "trl":
        client = TRLGenerationBackend(
            base_url,
            cfg["tokenizer"],
            timeout=float(cfg.get("request_timeout", 600.0)),
        )
        capabilities = frozenset({"text", "sampling", "weight_sync"})
    else:
        client = OpenAICompatibleBackend(
            base_url,
            cfg.get("model_id") or model,
            timeout=float(cfg.get("request_timeout", 600.0)),
            retries=int(cfg.get("retries", 2)),
        )
        capabilities = frozenset(
            {
                "text",
                "chat",
                "sampling",
                "tools",
                "structured",
                "multiple_choices",
            }
            | ({"vlm"} if modality == "vlm" else set())
        )
    return EngineHandle(
        backend=backend,
        model=model,
        base_url=base_url,
        client=client,
        capabilities=capabilities,
        metadata={"pid": process.pid, "command": command},
        _stop=lambda: _stop_process(process),
    )


def _external_engine(
    model: str, config: Mapping[str, Any], *, modality: str
) -> EngineHandle:
    backend = str(config.get("type", "openai"))
    base_url = config.get("base_url")
    if backend == "openrouter" and not base_url:
        base_url = "https://openrouter.ai/api"
    if not base_url:
        raise ValueError(f"base_url is required for external {backend} inference")
    if backend == "trl":
        client = TRLGenerationBackend(
            str(base_url),
            config["tokenizer"],
            timeout=float(config.get("request_timeout", 600.0)),
        )
        return EngineHandle(
            backend=backend,
            model=model,
            base_url=str(base_url),
            client=client,
            capabilities=frozenset({"text", "sampling", "weight_sync"}),
        )
    key_name = config.get("api_key_env")
    api_key = os.getenv(key_name) if key_name else None
    client = OpenAICompatibleBackend(
        str(base_url),
        str(config.get("model_id") or model),
        api_key=api_key,
        timeout=float(config.get("request_timeout", 600.0)),
        retries=int(config.get("retries", 2)),
    )
    return EngineHandle(
        backend=backend,
        model=model,
        base_url=str(base_url),
        client=client,
        capabilities=frozenset(
            {
                "text",
                "chat",
                "sampling",
                "tools",
                "structured",
                "multiple_choices",
            }
            | ({"vlm"} if modality == "vlm" else set())
        ),
    )


def _launch_ray_engine(
    model: str,
    config: Mapping[str, Any],
    visible_devices: list[int | str] | None,
    *,
    modality: str,
) -> EngineHandle:
    import ray

    gpu_count = len(visible_devices or ()) or int(config.get("tensor_parallel_size", 1))

    @ray.remote(num_gpus=gpu_count)
    class EngineActor:
        def start(self, model_ref, engine_config, model_modality):
            from ray.util import get_node_ip_address

            engine_config = dict(engine_config)
            engine_config["host"] = "0.0.0.0"
            assigned_devices = _assigned_visible_devices()
            self.handle = launch_engine(
                model_ref,
                engine_config,
                placement="local",
                visible_devices=assigned_devices,
                modality=model_modality,
            )
            port = _default_port(engine_config)
            base_url = f"http://{get_node_ip_address()}:{port}"
            return base_url, self.handle.capabilities, self.handle.metadata

        def stop(self):
            self.handle.stop()

    actor = EngineActor.remote()
    base_url, capabilities, metadata = ray.get(
        actor.start.remote(model, dict(config), modality)
    )
    if config.get("type") == "trl":
        client = TRLGenerationBackend(
            base_url,
            config["tokenizer"],
            timeout=float(config.get("request_timeout", 600.0)),
        )
    else:
        client = OpenAICompatibleBackend(
            base_url,
            str(config.get("model_id") or model),
            timeout=float(config.get("request_timeout", 600.0)),
            retries=int(config.get("retries", 2)),
        )

    def stop_actor() -> None:
        try:
            ray.get(actor.stop.remote())
        finally:
            ray.kill(actor, no_restart=True)

    return EngineHandle(
        backend=str(config.get("type")),
        model=model,
        base_url=base_url,
        client=client,
        capabilities=frozenset(capabilities),
        metadata={**metadata, "placement": "ray"},
        _stop=stop_actor,
    )


def _assigned_visible_devices() -> list[str] | None:
    for key in (
        "ROCR_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
    ):
        value = os.getenv(key)
        if value:
            return [item for item in value.split(",") if item]
    return None


def _default_port(config: Mapping[str, Any]) -> int:
    if config.get("port") is not None:
        return int(config["port"])
    return 8080 if config.get("type") == "llama_cpp" else 8000


def _wait_for_health(base_url: str, process, *, timeout: float) -> None:
    import requests

    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"Inference engine exited during startup with code {process.returncode}"
            )
        try:
            response = requests.get(f"{base_url}/health", timeout=2.0)
            if response.ok:
                return
        except requests.RequestException as exc:
            last_error = exc
        time.sleep(0.25)
    detail = f": {last_error}" if last_error else ""
    raise TimeoutError(f"Inference engine was not healthy within {timeout}s{detail}")


def _engine_environment(
    visible_devices: list[int | str] | None = None,
) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in _DISTRIBUTED_RANK_ENV_VARS
    }
    is_rocm = bool(getattr(__import__("torch").version, "hip", None))
    if visible_devices is not None:
        devices = ",".join(str(device) for device in visible_devices)
    elif is_rocm:
        devices = (
            env.get("HIP_VISIBLE_DEVICES")
            or env.get("ROCR_VISIBLE_DEVICES")
            or env.get("CUDA_VISIBLE_DEVICES")
        )
    else:
        devices = env.get("CUDA_VISIBLE_DEVICES")

    if devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = devices
    if is_rocm and devices is not None:
        env["HIP_VISIBLE_DEVICES"] = devices
    else:
        env.pop("HIP_VISIBLE_DEVICES", None)
    env.pop("ROCR_VISIBLE_DEVICES", None)
    return env


def _require_managed_backend(backend: str) -> None:
    try:
        available = importlib.util.find_spec(backend) is not None
    except (ImportError, ValueError):
        available = False
    if not available:
        raise ImportError(
            f"Managed inference backend {backend!r} is not installed in this "
            "environment"
        )


def _stop_process(process) -> None:
    if getattr(process, "_liquid_process_group_stopped", False) is True:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process._liquid_process_group_stopped = True
        return
    except OSError:
        if process.poll() is None:
            process.terminate()

    if process.poll() is None:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass

    # vLLM's EngineCore can outlive the CLI parent while retaining the GPU.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError:
        if process.poll() is None:
            process.kill()
    if process.poll() is None:
        process.wait(timeout=5)
    process._liquid_process_group_stopped = True


def _config_dict(config: Any) -> dict[str, Any]:
    if hasattr(config, "model_dump"):
        return config.model_dump(exclude_none=True)
    return dict(config or {})
