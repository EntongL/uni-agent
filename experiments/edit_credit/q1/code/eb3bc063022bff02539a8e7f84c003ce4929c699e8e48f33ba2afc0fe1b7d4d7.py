import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _phase1_kernel(P, T, BUF, total_elems, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    p = tl.load(P + offs, mask=mask, other=0.0)
    t = tl.load(T + offs, mask=mask, other=0.0)
    d = p - t
    sq = d * d
    local_sum = tl.sum(tl.where(mask, sq, 0.0), axis=0)
    tl.store(BUF + pid, local_sum)


@triton.jit
def _phase2_kernel(BUF, OUT, num_blocks, total_elems, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < num_blocks
    vals = tl.load(BUF + offs, mask=mask, other=0.0)
    total = tl.sum(tl.where(mask, vals, 0.0), axis=0)
    loss = total / total_elems
    logical_not_loss = tl.where(loss == 0.0, 1.0, 0.0)
    tl.store(OUT, logical_not_loss)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        total_elems = predictions.numel()
        device = predictions.device
        BLOCK_SIZE = 1024
        num_blocks = triton.cdiv(total_elems, BLOCK_SIZE)
        out = torch.empty((), device=device, dtype=torch.float32)
        buf = torch.empty(num_blocks, device=device, dtype=torch.float32)
        _phase1_kernel[(num_blocks,)](
            predictions, targets, buf, total_elems, BLOCK_SIZE=BLOCK_SIZE
        )
        _phase2_kernel[(1,)](
            buf, out, num_blocks, total_elems,
            BLOCK_SIZE=triton.next_power_of_2(num_blocks),
        )
        return out
