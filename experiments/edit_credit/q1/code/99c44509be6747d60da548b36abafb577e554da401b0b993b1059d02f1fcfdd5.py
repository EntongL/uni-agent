import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _phase1_kernel(P, T, BUF, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    p = tl.load(P + offs)
    t = tl.load(T + offs)
    d = p - t
    sq = d * d
    local_sum = tl.sum(sq, axis=0)
    tl.store(BUF + pid, local_sum)


@triton.jit
def _phase2_kernel(BUF, OUT, num_blocks, total_elems, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < num_blocks
    vals = tl.load(BUF + offs, mask=mask, other=0.0)
    total = tl.sum(vals, axis=0)
    loss = total / total_elems
    logical_not_loss = tl.where(loss == 0.0, 1.0, 0.0)
    tl.store(OUT, logical_not_loss)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        BLOCK_SIZE = 1024
        n = predictions.numel()
        nb = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
        device = predictions.device
        out = torch.empty((), device=device, dtype=torch.float32)
        buf = torch.empty(nb, device=device, dtype=torch.float32)
        _phase1_kernel[(nb,)](predictions, targets, buf, BLOCK_SIZE=BLOCK_SIZE)
        _phase2_kernel[(1,)](buf, out, nb, n, BLOCK_SIZE=triton.next_power_of_2(nb))
        return out
