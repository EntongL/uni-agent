import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    count = tl.zeros((), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)
        count += tl.sum(mask.to(tl.float32))
    mean = total / count
    var = total_sq / count - mean * mean
    std = tl.sqrt(tl.maximum(var, 0.0))
    result = tl.where(std != 0, 1, 0)
    tl.store(out_ptr, result.to(tl.int8))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(1, device=x.device, dtype=torch.bool)
        N = x.numel()
        BLOCK = 1024
        _std_all_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out
