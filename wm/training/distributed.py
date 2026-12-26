"""Data-parallel training on several GPUs of one node: one process per GPU, started by torchrun.

There is no model wrapper. Every process holds the full model, trains on its own share of each batch
and averages the gradients before the optimizer step, so checkpoints look the same as on one GPU.
Without torchrun every function here does nothing.
"""
from __future__ import annotations

import os
from datetime import timedelta
from typing import Iterable

import torch
import torch.distributed as dist
from torch import Tensor, nn


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def setup_distributed(cuda: bool = True) -> tuple[int, int, torch.device]:
    """Returns (rank, number of processes, device)."""
    cuda = cuda and torch.cuda.is_available()
    if "LOCAL_RANK" not in os.environ:
        return 0, 1, torch.device("cuda" if cuda else "cpu")
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=30))
    return dist.get_rank(), dist.get_world_size(), device


def cleanup_distributed() -> None:
    if is_distributed():
        dist.destroy_process_group()


def split_batch(batch_size: int, world_size: int) -> int:
    """This process's share of a batch, rounded: 256 on 3 GPUs becomes 85 each, 255 in total."""
    return max(1, round(batch_size / world_size))


def seed_process(seed: int, rank: int, start_iter: int = 0) -> None:
    """Different noise, dropout and clip windows on each GPU, and after each resume."""
    torch.manual_seed(seed + 1_000 * start_iter + rank)


def broadcast_model(model: nn.Module) -> None:
    """Give every process the first one's weights."""
    if is_distributed():
        for tensor in model.state_dict().values():
            dist.broadcast(tensor, src=0)


def mean_across_ranks(tensor: Tensor) -> Tensor:
    if is_distributed():
        tensor = tensor.clone()
        dist.all_reduce(tensor)
        tensor /= dist.get_world_size()
    return tensor


def average_gradients(params: Iterable[Tensor]) -> None:
    """Average the gradients over all processes, in one transfer. A parameter that got a gradient on
    only some GPUs counts as zero on the others; one without any gradient keeps None, so the
    optimizer skips it as it does on one GPU."""
    if not is_distributed():
        return
    params = [p for p in params if p.requires_grad]
    has_grad = torch.tensor([p.grad is not None for p in params], dtype=torch.float32, device=params[0].device)
    dist.all_reduce(has_grad)
    params = [p for p, used in zip(params, has_grad.tolist()) if used]
    flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in params])
    dist.all_reduce(flat)
    flat /= dist.get_world_size()
    for p, grad in zip(params, flat.split([p.numel() for p in params])):
        p.grad = grad.view_as(p)
