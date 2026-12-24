import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x is a 1D-contiguous view of the full tensor, length N
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    count = tl.zeros((), dtype=tl.float32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        vals = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)
        count += tl.sum(mask.to(tl.float32))
    n = tl.maximum(count, 1.0)
    mean = total / n
    var = total_sq / n - mean * mean
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var)
    # torch.all(std) -> std is a scalar tensor; all() of a scalar is its bool
    result = tl.where(std != 0, 1, 0)
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty((), device=x.device, dtype=torch.int32)
        n = x.numel()
        BLOCK = 1024
        grid = (1,)
        _std_all_kernel[(grid,)](x, out, n, BLOCK=BLOCK)
        return out
