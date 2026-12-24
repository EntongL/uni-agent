import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_mean_kernel(logits_ptr, targets_ptr, loss_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    total_programs = tl.num_programs(0)
    block_start = pid * BLOCK_SIZE
    total = 0.0
    for off in range(block_start, N, total_programs * BLOCK_SIZE):
        mask = off < N
        x = tl.load(logits_ptr + off, mask=mask, other=0.0)
        y = tl.load(targets_ptr + off, mask=mask, other=0.0)
        z = tl.maximum(x, 0.0)
        loss = z + tl.log1p(tl.exp(-tl.abs(x))) - y * x
        loss = tl.maximum(loss, 0.0)
        loss = tl.minimum(loss, 1.0)
        total += tl.sum(loss, 0)
    # reduce across programs with atomics into scalar
    tl.atomic_add(loss_ptr, total)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.contiguous()
        targets = targets.contiguous()
        N = logits.numel()
        loss_scalar = torch.zeros(1, dtype=logits.dtype, device=logits.device)
        BLOCK_SIZE = 1024
        NUM_PROGS = 256
        _bce_mean_kernel[(NUM_PROGS,)](logits, targets, loss_scalar, N, BLOCK_SIZE=BLOCK_SIZE)
        mean = loss_scalar[0] / N
        return mean


def get_inputs():
    logits = torch.randn(128, 10)
    targets = torch.empty(128, 10).random_(2)
    return [logits, targets]


def get_init_inputs():
    return []
