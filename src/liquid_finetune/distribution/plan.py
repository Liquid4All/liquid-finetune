from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import tomllib
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal, Mapping

from liquid_finetune import LIQUID_FINETUNE_DIR
from liquid_finetune.checkpointing.model_info import is_moe_model_from_name
from liquid_finetune.training.objectives import is_vision_dataset, objective_name


Launcher = Literal["local", "ray"]


TARGET_PROFILES: dict[str, dict[str, Any]] = {
    "modal:a100": {
        "version": 1,
        "platform": "modal",
        "accelerator_family": "cuda",
        "accelerator": "NVIDIA A100",
        "compatible_accelerators": ["A100"],
        "accelerator_count": 1,
        "supported_dtypes": ["float32", "float16", "bfloat16"],
        "environment_profile": "train-cuda",
    },
    "modal:h100": {
        "version": 1,
        "platform": "modal",
        "accelerator_family": "cuda",
        "accelerator": "NVIDIA H100",
        "compatible_accelerators": ["H100", "H200"],
        "accelerator_count": 1,
        "supported_dtypes": ["float32", "float16", "bfloat16"],
        "environment_profile": "train-cuda",
    },
    "modal:l40s": {
        "version": 1,
        "platform": "modal",
        "accelerator_family": "cuda",
        "accelerator": "NVIDIA L40S",
        "compatible_accelerators": ["L40S"],
        "accelerator_count": 1,
        "supported_dtypes": ["float32", "float16", "bfloat16"],
        "environment_profile": "train-cuda",
    },
    "modal:b200": {
        "version": 1,
        "platform": "modal",
        "accelerator_family": "cuda",
        "accelerator": "NVIDIA B200",
        "compatible_accelerators": ["B200", "GB200"],
        "accelerator_count": 1,
        "supported_dtypes": ["float32", "float16", "bfloat16"],
        "environment_profile": "train-cuda",
    },
    "slurm:amd-mi300x": {
        "version": 1,
        "platform": "slurm",
        "accelerator_family": "rocm",
        "accelerator": "AMD Instinct MI300X",
        "compatible_accelerators": ["MI300X", "gfx942"],
        "accelerator_count": 1,
        "supported_dtypes": ["float32", "float16", "bfloat16"],
        "environment_profile": "train-rocm",
    },
    "slurm:amd-mi325x": {
        "version": 1,
        "platform": "slurm",
        "accelerator_family": "rocm",
        "accelerator": "AMD Instinct MI325X",
        "compatible_accelerators": ["MI325X", "gfx942"],
        "accelerator_count": 1,
        "supported_dtypes": ["float32", "float16", "bfloat16"],
        "environment_profile": "train-rocm",
    },
}


@dataclass(frozen=True)
class ExecutionPlan:
    launcher: Launcher
    world_size: int
    data_parallel_size: int
    tensor_parallel_size: int
    context_parallel_size: int
    expert_parallel_size: int
    device: str
    dtype: str
    attention: str
    kernels: tuple[str, ...]
    environment_profile: str | None = None
    target: str | None = None
    unresolved: tuple[str, ...] = ()

    @property
    def is_final(self) -> bool:
        return not self.unresolved

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["kernels"] = list(self.kernels)
        value["unresolved"] = list(self.unresolved)
        value["final"] = self.is_final
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ExecutionPlan:
        fields = {
            key: item for key, item in value.items() if key in cls.__dataclass_fields__
        }
        fields["kernels"] = tuple(fields.get("kernels", ()))
        fields["unresolved"] = tuple(fields.get("unresolved", ()))
        return cls(**fields)


def probe_runtime() -> dict[str, Any]:
    facts: dict[str, Any] = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "accelerator_family": "cpu",
        "accelerator_count": 0,
        "accelerators": [],
        "supported_dtypes": ["float32"],
        "packages": _package_versions(
            "torch", "transformers", "trl", "ray", "vllm", "sglang", "liger-kernel"
        ),
        "features": {
            "flash_attention_2": False,
            "liger": _module_available("liger_kernel"),
            "vllm": _module_available("vllm"),
            "sglang": _module_available("sglang"),
        },
        "feature_reasons": {},
        "lock_fingerprints": _lock_fingerprints(),
    }

    try:
        import torch
    except ImportError:
        return facts

    facts["torch"] = str(torch.__version__)
    if not torch.cuda.is_available():
        facts["feature_reasons"]["flash_attention_2"] = "no accelerator is available"
        return facts

    is_rocm = bool(getattr(torch.version, "hip", None))
    facts["accelerator_family"] = "rocm" if is_rocm else "cuda"
    flash_available, flash_reason = _flash_attention_2_status(is_rocm=is_rocm)
    facts["features"]["flash_attention_2"] = flash_available
    facts["feature_reasons"]["flash_attention_2"] = flash_reason
    facts["runtime"] = torch.version.hip if is_rocm else torch.version.cuda
    facts["accelerator_count"] = torch.cuda.device_count()
    facts["supported_dtypes"] = ["float32", "float16", "bfloat16"]
    accelerators = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        item = {
            "index": index,
            "name": properties.name,
            "memory_bytes": properties.total_memory,
        }
        if is_rocm:
            item["architecture"] = getattr(properties, "gcnArchName", None)
        else:
            item["compute_capability"] = list(torch.cuda.get_device_capability(index))
        accelerators.append(item)
    facts["accelerators"] = accelerators
    return facts


def resolve_execution(
    job_config: Any,
    runtime_info: Mapping[str, Any] | None = None,
    *,
    target: str | None = None,
) -> ExecutionPlan:
    target = target or os.getenv("LIQUID_TARGET_PROFILE")
    profile = _target_profile(target)
    if runtime_info is not None and target is not None:
        errors = validate_runtime_profile(runtime_info, target)
        if errors:
            raise ValueError("; ".join(errors))
    train_config = _mapping(_get(job_config, "training_config", {}))
    ray_config = _mapping(
        _get(job_config, "ray", None) or _get(job_config, "ray_config", None)
    )
    training_type = str(_get(job_config, "training_type", "sft"))
    if _is_unresolved_job_config(job_config):
        from liquid_finetune.config.parser import resolve_training_config

        training_type, resolved_training, _ = resolve_training_config(job_config)
        train_config = resolved_training.value
    objective = objective_name(training_type)
    dataset = _get(job_config, "dataset", None)
    dataset_type = _get(dataset, "dataset_type", None) or _get(dataset, "type", None)
    vision = is_vision_dataset(dataset_type) or training_type.startswith("vlm_")
    model_name = _get(job_config, "model_name", None)

    world_size = _requested_world_size(job_config, ray_config, runtime_info, profile)
    tp_size = int(train_config.get("tensor_parallel_size", 1) or 1)
    cp_size = int(train_config.get("context_parallel_size", 1) or 1)
    if tp_size > 1:
        raise ValueError(
            "tensor_parallel_size > 1 is not implemented for training; "
            "use data/FSDP/expert parallelism"
        )
    if cp_size > 1:
        raise ValueError("context_parallel_size > 1 is not implemented for training")
    moe_config = _mapping(train_config.get("moe_training"))
    ep_size = int(moe_config.get("expert_parallel_size", 1) or 1)
    model_parallel_size = tp_size * cp_size * ep_size
    if world_size % model_parallel_size:
        raise ValueError(
            f"world_size={world_size} must be divisible by tensor ({tp_size}) × "
            f"context ({cp_size}) × expert ({ep_size}) parallel size"
        )

    facts = runtime_info or profile
    family = str((facts or {}).get("accelerator_family", "unknown"))
    # LFT model loaders materialize trainable models in BF16. TrainingArguments
    # `bf16` controls autocast, not the model parameter dtype reported here.
    dtype = "bfloat16"
    supported_dtypes = set((facts or {}).get("supported_dtypes", ()))
    if supported_dtypes and dtype not in supported_dtypes:
        raise ValueError(
            f"{dtype} is not supported by target/runtime {target or family}"
        )

    features = _mapping((facts or {}).get("features"))
    if (
        objective == "grpo"
        and train_config.get("use_vllm", False)
        and "vllm" in features
        and not features["vllm"]
    ):
        raise ValueError("This GRPO configuration requires vLLM, but it is unavailable")
    if (
        train_config.get("use_liger_kernel", False)
        and "liger" in features
        and not features["liger"]
    ):
        raise ValueError("use_liger_kernel is enabled, but Liger is unavailable")
    attention = "sdpa"
    if (
        vision
        and objective == "sft"
        and family == "rocm"
        and features.get("flash_attention_2")
    ):
        attention = "text:flash_attention_2,vision:sdpa"
    elif not vision and features.get("flash_attention_2"):
        attention = "flash_attention_2"

    kernels = []
    if features.get("liger") and train_config.get("use_liger_kernel", False):
        kernels.append("liger")
    if (
        training_type.startswith("moe_")
        or bool(moe_config)
        or (model_name and is_moe_model_from_name(str(model_name)))
    ):
        kernels.append("grouped_mm")

    auxiliary_services = _uses_auxiliary_services(job_config, objective, train_config)
    launcher: Launcher = "ray" if world_size > 1 or auxiliary_services else "local"
    if os.getenv("LIQUID_LAUNCHER", "auto").lower() == "ray":
        launcher = "ray"

    unresolved = []
    if runtime_info is None:
        if profile is None:
            unresolved.append("accelerator")
        unresolved.extend(("runtime", "kernel_availability"))
    elif int(facts.get("accelerator_count", world_size)) < world_size:
        raise ValueError(
            f"Requested world_size={world_size}, but target/runtime exposes "
            f"{facts.get('accelerator_count', 0)} accelerator(s)"
        )

    return ExecutionPlan(
        launcher=launcher,
        world_size=world_size,
        data_parallel_size=world_size // model_parallel_size,
        tensor_parallel_size=tp_size,
        context_parallel_size=cp_size,
        expert_parallel_size=ep_size,
        device=family,
        dtype=dtype,
        attention=attention,
        kernels=tuple(kernels),
        environment_profile=(
            (facts or {}).get("environment_profile")
            or {"cuda": "train-cuda", "rocm": "train-rocm"}.get(family)
        ),
        target=target,
        unresolved=tuple(unresolved),
    )


def _is_unresolved_job_config(value: Any) -> bool:
    from liquid_finetune.config.job_config import JobConfig

    return isinstance(value, JobConfig)


def validate_runtime_profile(runtime_info: Mapping[str, Any], target: str) -> list[str]:
    profile = _target_profile(target)
    errors = []
    if runtime_info.get("accelerator_family") != profile["accelerator_family"]:
        errors.append(
            f"accelerator family is {runtime_info.get('accelerator_family')}, "
            f"expected {profile['accelerator_family']}"
        )
    if int(runtime_info.get("accelerator_count", 0)) < int(
        profile["accelerator_count"]
    ):
        errors.append(
            f"found {runtime_info.get('accelerator_count', 0)} accelerator(s), "
            f"expected at least {profile['accelerator_count']}"
        )
    accelerators = runtime_info.get("accelerators") or []
    compatible = profile.get("compatible_accelerators") or []
    if accelerators and compatible:
        identities = [
            " ".join(
                str(value)
                for value in (item.get("name"), item.get("architecture"))
                if value
            )
            for item in accelerators
        ]
        if any(
            not any(marker.lower() in identity.lower() for marker in compatible)
            for identity in identities
        ):
            errors.append(f"accelerator is {identities}, expected one of {compatible}")
    packages = _mapping(runtime_info.get("packages"))
    if packages:
        expected = _locked_core_versions(profile["environment_profile"])
        actual = {**packages, "torch": runtime_info.get("torch")}
        for name, expected_version in expected.items():
            actual_version = actual.get(name)
            if actual_version is None:
                errors.append(f"required package {name} is not installed")
            elif not _version_matches(str(actual_version), expected_version):
                errors.append(
                    f"{name} is {actual_version}, expected {expected_version} "
                    f"from {profile['environment_profile']}"
                )
    return errors


def write_run_manifest(
    output_dir: str | os.PathLike,
    *,
    plan: ExecutionPlan,
    runtime_info: Mapping[str, Any] | None = None,
    original_config: Any | None = None,
) -> Path:
    path = Path(output_dir) / "run_manifest.json"
    existing = {}
    if path.is_file():
        try:
            existing = json.loads(path.read_text())
        except (OSError, ValueError):
            existing = {}
    payload = {
        **existing,
        "execution_plan": plan.to_dict(),
        "runtime": _jsonable(runtime_info) if runtime_info is not None else None,
        "git_sha": _git_sha(),
        "image_fingerprint": os.getenv("LIQUID_IMAGE_FINGERPRINT"),
    }
    if original_config is not None:
        config = _jsonable(original_config)
        payload["config"] = config
        payload["dataset_fingerprint"] = _dataset_fingerprint(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def _requested_world_size(job_config, ray_config, runtime_info, profile) -> int:
    configured = ray_config.get("num_workers")
    if configured is not None:
        return _positive_int(configured, "ray.num_workers")

    slurm = _mapping(_get(job_config, "slurm", None))
    nodes = int(slurm.get("nodes", 1) or 1)
    if slurm.get("gpus_per_node") is not None:
        return nodes * _positive_int(slurm["gpus_per_node"], "slurm.gpus_per_node")
    if slurm:
        tasks = _positive_int(slurm.get("ntasks_per_node", 1), "slurm.ntasks_per_node")
        gpus = _positive_int(slurm.get("gpus_per_task", 1), "slurm.gpus_per_task")
        return nodes * tasks * gpus

    modal = _mapping(_get(job_config, "modal", None))
    gpu = modal.get("gpu")
    if isinstance(gpu, str) and ":" in gpu:
        _, count = gpu.rsplit(":", 1)
        if count.isdigit():
            return _positive_int(count, "modal.gpu count")

    kuberay = _mapping(_get(job_config, "kuberay", None))
    if kuberay:
        replicas = _positive_int(
            kuberay.get("worker_replicas", kuberay.get("gpu_count", 1)),
            "kuberay.worker_replicas",
        )
        per_worker = _positive_int(
            kuberay.get("gpus_per_worker", 1), "kuberay.gpus_per_worker"
        )
        return replicas * per_worker

    for key in ("LIQUID_RAY_NUM_WORKERS", "LIQUID_NUM_WORKERS"):
        if os.getenv(key):
            return _positive_int(os.environ[key], key)

    facts = runtime_info or profile
    count = int((facts or {}).get("accelerator_count", 1) or 1)
    return max(1, count)


def _uses_auxiliary_services(job_config, objective: str, train_config) -> bool:
    if _get(job_config, "async_eval", None):
        return True
    if objective != "grpo":
        return False
    if train_config.get("vllm_mode", "colocate") != "colocate":
        return True
    rollout = _mapping(_get(job_config, "grpo_rollout", None))
    return int(rollout.get("tensor_parallel_size", 1) or 1) > 1


def _target_profile(target: str | None) -> dict[str, Any] | None:
    if target is None:
        return None
    try:
        return TARGET_PROFILES[target]
    except KeyError as exc:
        raise ValueError(
            f"Unknown target profile {target!r}. Available: {sorted(TARGET_PROFILES)}"
        ) from exc


def _get(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(key, default)
    return getattr(value, key, default)


def _mapping(value: Any) -> Mapping[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_none=True)
    if hasattr(value, "value"):
        return _mapping(value.value)
    raise TypeError(f"Expected a mapping, got {type(value).__name__}")


def _positive_int(value: Any, name: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise ValueError(f"{name} must be at least 1")
    return parsed


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _flash_attention_2_status(*, is_rocm: bool) -> tuple[bool, str]:
    del is_rocm
    if not _module_available("flash_attn"):
        return False, "flash-attn is not installed"
    try:
        from flash_attn import flash_attn_func, flash_attn_varlen_func  # noqa: F401
    except Exception as exc:
        return False, f"flash-attn import failed: {exc}"
    return True, "flash-attn 2 is usable"


def _package_versions(*names: str) -> dict[str, str | None]:
    packages = {}
    for name in names:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return packages


def _lock_fingerprints() -> dict[str, str]:
    fingerprints = {}
    for name, path in {
        "train-cuda": LIQUID_FINETUNE_DIR / "uv.lock",
        "train-rocm": LIQUID_FINETUNE_DIR / "envs" / "rocm" / "uv.lock",
    }.items():
        if path.is_file():
            fingerprints[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return fingerprints


def _locked_core_versions(profile: str) -> dict[str, str]:
    path = {
        "train-cuda": LIQUID_FINETUNE_DIR / "uv.lock",
        "train-rocm": LIQUID_FINETUNE_DIR / "envs" / "rocm" / "uv.lock",
    }.get(profile)
    if path is None or not path.is_file():
        return {}
    packages = {
        item["name"]: item["version"]
        for item in tomllib.loads(path.read_text()).get("package", ())
        if "version" in item
    }
    return {
        name: packages[name]
        for name in ("torch", "transformers", "trl", "ray")
        if name in packages
    }


def _version_matches(actual: str, expected: str) -> bool:
    if "+" in expected:
        return actual == expected
    return actual.split("+", 1)[0] == expected


def _git_sha() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=LIQUID_FINETUNE_DIR,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump(by_alias=True, exclude_none=True))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _dataset_fingerprint(config: Mapping[str, Any]) -> str | None:
    dataset = config.get("dataset")
    if not isinstance(dataset, Mapping):
        return None
    encoded = json.dumps(dataset, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()
