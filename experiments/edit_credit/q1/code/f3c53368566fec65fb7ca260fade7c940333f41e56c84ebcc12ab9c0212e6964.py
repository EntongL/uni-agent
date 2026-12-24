import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_loss_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, numel, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        x = tl.load(x_ptr + idx, mask=mask)
        ax = tl.abs(x)
        loss = tl.where(ax < 1.0, 0.5 * x * x, ax - 0.5)
        tl.store(out_ptr + idx, loss, mask=mask)


@triton.jit
def _mean_kernel(in_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, numel, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        total += tl.load(in_ptr + idx, mask=mask, other=0.0)
    tl.store(out_ptr, tl.sum(total, axis=0) / numel)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        numel = x.numel()
        loss = torch.empty_like(x)
        out = torch.empty(1, device=x.device, dtype=x.dtype)
        BLOCK = 256
        _smooth_l1_loss_kernel[(256,)](x, loss, numel, BLOCK=BLOCK)
        _mean_kernel[(1,)](loss, out, numel, BLOCK=BLOCK)
        return out
