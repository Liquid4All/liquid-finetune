from __future__ import annotations

import os
import socket
from dataclasses import dataclass


@dataclass(frozen=True)
class VLLMRolloutResourcePlan:
    """GPU/resource plan for local GRPO server-mode rollouts.

    Users configure counts, not ids. The ids here are an internal contiguous
    assignment relative to the driver's current ``CUDA_VISIBLE_DEVICES``:
    vLLM gets the first ``server_gpus`` devices, the optional judge gets the
    next ``judge_gpus`` devices, and Ray training gets the next
    ``training_gpus`` devices.
    """

    total_gpus: int
    server_gpu_ids: list[int]
    judge_gpu_ids: list[int]
    training_gpu_ids: list[int]
    visible_device_tokens: list[str]
    num_training_workers: int

    @property
    def launches_local_server(self) -> bool:
        return bool(self.server_gpu_ids)

    @property
    def launches_local_judge(self) -> bool:
        return bool(self.judge_gpu_ids)

    @property
    def server_cuda_visible_devices(self) -> str:
        return ",".join(
            self.visible_device_tokens[gpu_id] for gpu_id in self.server_gpu_ids
        )

    @property
    def judge_cuda_visible_devices(self) -> str:
        return ",".join(
            self.visible_device_tokens[gpu_id] for gpu_id in self.judge_gpu_ids
        )

    @property
    def training_cuda_visible_devices(self) -> str:
        return ",".join(
            self.visible_device_tokens[gpu_id] for gpu_id in self.training_gpu_ids
        )

    @property
    def uses_custom_training_visibility(self) -> bool:
        return self.training_gpu_ids != list(range(self.total_gpus))

    @property
    def resources_per_worker(self) -> dict[str, float]:
        return {"GPU": 1.0}


def resolve_vllm_rollout_plan(
    total_gpus: int,
    grpo_rollout_cfg: dict | None,
    *,
    vllm_mode: str,
    is_multi_node: bool,
    reserve_judge: bool = False,
) -> VLLMRolloutResourcePlan:
    """Resolve a local vLLM server/training GPU split.

    Supported ``grpo_rollout`` keys:

    * ``server_gpus``: number of local GPUs to reserve for ``trl vllm-serve``.
    * ``dedicated_gpus``: legacy alias for ``server_gpus``.
    * ``training_gpus``: optional number of GPUs for Ray training. Defaults to
      all GPUs not reserved for vLLM. When set without ``server_gpus``, the
      remaining GPUs are reserved for the local vLLM server.
    * ``judge_gpus``: number of local GPUs to reserve for the judge LLM server.
      Defaults to 1 when a local judge is enabled.
    """
    cfg = grpo_rollout_cfg or {}
    if total_gpus < 1:
        return VLLMRolloutResourcePlan(
            total_gpus=total_gpus,
            server_gpu_ids=[],
            judge_gpu_ids=[],
            training_gpu_ids=[],
            visible_device_tokens=[],
            num_training_workers=0,
        )

    all_gpu_ids = list(range(total_gpus))
    visible_device_tokens = _visible_device_tokens(total_gpus)
    if vllm_mode != "server" and not reserve_judge:
        return VLLMRolloutResourcePlan(
            total_gpus=total_gpus,
            server_gpu_ids=[],
            judge_gpu_ids=[],
            training_gpu_ids=all_gpu_ids,
            visible_device_tokens=visible_device_tokens,
            num_training_workers=total_gpus,
        )

    if vllm_mode != "server":
        server_gpus = 0
        judge_gpus = _resolve_judge_gpu_count(total_gpus, cfg, reserve_judge)
        training_gpus = _resolve_training_gpu_count(
            total_gpus=total_gpus,
            server_gpus=server_gpus,
            judge_gpus=judge_gpus,
            cfg=cfg,
        )
    else:
        server_gpus, judge_gpus, training_gpus = _resolve_server_training_gpu_counts(
            total_gpus,
            cfg,
            reserve_judge=reserve_judge,
        )

    if is_multi_node and (server_gpus or judge_gpus or "training_gpus" in cfg):
        raise NotImplementedError(
            "Local GRPO GPU partitioning is single-node only. For "
            "multi-node GRPO, use vllm_mode: colocate or point "
            "vllm_server_base_url and judge base_url at externally managed "
            "servers without setting server_gpus/judge_gpus/training_gpus."
        )

    server_gpu_ids = all_gpu_ids[:server_gpus]
    judge_start = server_gpus
    judge_gpu_ids = all_gpu_ids[judge_start : judge_start + judge_gpus]
    train_start = server_gpus + judge_gpus
    training_gpu_ids = all_gpu_ids[train_start : train_start + training_gpus]

    return VLLMRolloutResourcePlan(
        total_gpus=total_gpus,
        server_gpu_ids=server_gpu_ids,
        judge_gpu_ids=judge_gpu_ids,
        training_gpu_ids=training_gpu_ids,
        visible_device_tokens=visible_device_tokens,
        num_training_workers=training_gpus,
    )


def plan_gpu_split(
    total_gpus: int, grpo_rollout_cfg: dict
) -> tuple[list[int], list[int]]:
    """Decide which GPUs go to training vs vLLM.

    Training uses the *trailing* GPUs so the lowest-indexed devices stay
    with vLLM, a common convention that keeps the training process on
    a contiguous device range after we set ``CUDA_VISIBLE_DEVICES``.

    Returns ``(vllm_gpu_ids, train_gpu_ids)`` as local visible-device ordinals.
    """
    plan = resolve_vllm_rollout_plan(
        total_gpus,
        grpo_rollout_cfg,
        vllm_mode="server",
        is_multi_node=False,
    )
    return plan.server_gpu_ids, plan.training_gpu_ids


def _resolve_server_training_gpu_counts(
    total_gpus: int,
    cfg: dict,
    *,
    reserve_judge: bool,
) -> tuple[int, int, int]:
    judge_gpus = _resolve_judge_gpu_count(total_gpus, cfg, reserve_judge)
    server_gpus = _resolve_explicit_server_gpu_count(total_gpus, cfg)
    if server_gpus is None and "training_gpus" in cfg:
        training_gpus = _coerce_gpu_count(cfg["training_gpus"], "training_gpus")
        if training_gpus < 1:
            raise ValueError(
                "GRPO rollout plan leaves no GPUs for training. Set "
                "grpo_rollout.training_gpus >= 1."
            )
        if training_gpus > total_gpus:
            raise ValueError(
                f"grpo_rollout.training_gpus={training_gpus} exceeds available "
                f"GPUs ({total_gpus})."
            )
        if training_gpus + judge_gpus >= total_gpus:
            raise ValueError(
                "grpo_rollout.training_gpus leaves no GPUs for the local vLLM "
                "server after reserving judge_gpus. Reserve fewer training GPUs, "
                "or set server_gpus: 0 and provide an externally managed vLLM "
                "server."
            )
        return total_gpus - training_gpus - judge_gpus, judge_gpus, training_gpus

    server_gpus = server_gpus or 0
    training_gpus = _resolve_training_gpu_count(
        total_gpus=total_gpus,
        server_gpus=server_gpus,
        judge_gpus=judge_gpus,
        cfg=cfg,
    )
    return server_gpus, judge_gpus, training_gpus


def _resolve_explicit_server_gpu_count(total_gpus: int, cfg: dict) -> int | None:
    if "server_gpus" in cfg:
        key = "server_gpus"
        raw = cfg[key]
    elif "dedicated_gpus" in cfg:
        key = "dedicated_gpus"
        raw = cfg[key]
    else:
        return None

    server_gpus = _coerce_gpu_count(raw, key)
    if server_gpus > total_gpus:
        raise ValueError(
            f"grpo_rollout.{key}={server_gpus} exceeds available GPUs ({total_gpus})."
        )
    return server_gpus


def _resolve_training_gpu_count(
    *,
    total_gpus: int,
    server_gpus: int,
    judge_gpus: int,
    cfg: dict,
) -> int:
    remaining = total_gpus - server_gpus - judge_gpus
    raw = cfg.get("training_gpus")
    training_gpus = (
        remaining if raw is None else _coerce_gpu_count(raw, "training_gpus")
    )
    if training_gpus < 1:
        raise ValueError(
            "GRPO rollout plan leaves no GPUs for training. Set "
            "grpo_rollout.training_gpus >= 1 or reserve fewer server_gpus/judge_gpus."
        )
    if server_gpus + judge_gpus + training_gpus > total_gpus:
        raise ValueError(
            "GRPO rollout plan requests "
            f"{server_gpus} server GPU(s) + {judge_gpus} judge GPU(s) + "
            f"{training_gpus} training GPU(s), "
            f"but only {total_gpus} GPU(s) are visible."
        )
    return training_gpus


def _resolve_judge_gpu_count(total_gpus: int, cfg: dict, reserve_judge: bool) -> int:
    if not reserve_judge:
        return 0

    raw = cfg.get("judge_gpus")
    judge_gpus = _coerce_gpu_count(raw, "judge_gpus") if raw is not None else 1
    if reserve_judge and judge_gpus < 1:
        raise ValueError(
            "rewards.judge requires at least one local judge GPU unless "
            "`rewards.judge.base_url` points at an external judge server."
        )
    if judge_gpus > total_gpus:
        raise ValueError(
            f"grpo_rollout.judge_gpus={judge_gpus} exceeds available GPUs "
            f"({total_gpus})."
        )
    return judge_gpus


def _coerce_gpu_count(value, key: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"grpo_rollout.{key} must be an integer, got {value!r}.")
    count = int(value)
    if count < 0:
        raise ValueError(f"grpo_rollout.{key} must be >= 0, got {count}.")
    return count


def _visible_device_tokens(total_gpus: int) -> list[str]:
    raw_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw_visible_devices:
        tokens = [
            token.strip() for token in raw_visible_devices.split(",") if token.strip()
        ]
        if len(tokens) >= total_gpus:
            return tokens[:total_gpus]
    return [str(gpu_id) for gpu_id in range(total_gpus)]


def resolve_server_host(host: str | None) -> str:
    """Resolve a ``vllm_server_host`` YAML value.

    Special values:

    * ``None`` / ``"auto"``: the current node's hostname, resolved via
      ``SLURMD_NODENAME`` (if running under SLURM) or ``socket.gethostname()``.
      On a single-node dev box this resolves to the machine's own hostname,
      which the workers can reach over loopback.
    * Any other string: used verbatim.
    """
    if not host or host == "auto":
        return os.environ.get("SLURMD_NODENAME") or socket.gethostname()
    return host
