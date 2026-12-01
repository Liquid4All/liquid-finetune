from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch.distributed as dist

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh

    from liquid_finetune.distribution.plan import ExecutionPlan

logger = logging.getLogger(__name__)


def mesh_shape(plan: ExecutionPlan) -> tuple[tuple[int, ...], tuple[str, ...]]:
    sizes = (
        plan.data_parallel_size,
        plan.tensor_parallel_size,
        plan.context_parallel_size,
        plan.expert_parallel_size,
    )
    names = ("dp", "tp", "cp", "ep")
    selected = [
        (size, name)
        for size, name in zip(sizes, names, strict=True)
        if size > 1 or name == "dp"
    ]
    return tuple(size for size, _ in selected), tuple(name for _, name in selected)


def create_device_mesh(plan: ExecutionPlan, *, device_type: str = "cuda") -> DeviceMesh:
    from torch.distributed.device_mesh import init_device_mesh

    shape, names = mesh_shape(plan)
    mesh = init_device_mesh(device_type, shape, mesh_dim_names=names)
    logger.info(
        "Parallel mesh: shape=%s dimensions=%s rank=%s",
        shape,
        names,
        dist.get_rank(),
    )
    return mesh


def expert_parallel_config(mesh: DeviceMesh, *, num_experts: int) -> dict:
    if "ep" not in mesh.mesh_dim_names:
        raise ValueError("Execution plan does not contain expert parallelism")
    ep_mesh = mesh["ep"]
    ep_size = ep_mesh.size()
    if num_experts % ep_size:
        raise ValueError(
            f"num_experts ({num_experts}) must be divisible by ep_size ({ep_size})"
        )
    ep_group = ep_mesh.get_group()
    ep_rank = dist.get_rank(ep_group)
    local_count = num_experts // ep_size
    local_indices = list(range(ep_rank * local_count, (ep_rank + 1) * local_count))
    coordinate = mesh.get_coordinate()
    if coordinate is None:
        raise RuntimeError("Current rank is not part of the parallel device mesh")
    dp_rank = coordinate[mesh.mesh_dim_names.index("dp")]
    return {
        "ep_group": ep_group,
        "dp_rank": dp_rank,
        "ep_rank": ep_rank,
        "ep_size": ep_size,
        "n_local_experts": local_count,
        "local_expert_indices": local_indices,
        "num_experts": num_experts,
    }
