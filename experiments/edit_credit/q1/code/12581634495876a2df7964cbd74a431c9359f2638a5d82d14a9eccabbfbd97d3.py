import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(X, Out, N, BLOCK: tl.constexpr):
    total = tl.zeros((1,), dtype=tl.float64)
    total_sq = tl.zeros((1,), dtype=tl.float64)
    count = tl.zeros((1,), dtype=tl.float64)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        vals = tl.load(X + offs, mask=mask, other=0.0).to(tl.float64)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)
        count += tl.sum(mask.to(tl.float64))
    n = tl.maximum(count, 1.0)
    mean = total / n
    var = total_sq / n - mean * mean
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var)
    all_val = tl.min(tl.where(std > 0.0, 1, 0))
    tl.store(Out, all_val.to(tl.int8))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((), dtype=torch.int8, device=x.device)
        n = x.numel()
        BLOCK = 1024
        grid = (1,)
        _std_all_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out.to(torch.bool)
