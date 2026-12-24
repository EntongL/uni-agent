import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(X, OUT, N, BLOCK: tl.constexpr):
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    count = tl.zeros((), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)
        count += tl.sum(mask.to(tl.float32))
    mean = total / count
    var = total_sq / count - mean * mean
    std = tl.sqrt(tl.maximum(var, 0.0))
    # torch.all(std) -> bool tensor: std is scalar, all() of scalar is its truthiness
    result = std != 0
    tl.store(OUT, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty((), dtype=torch.bool, device=x.device)
        n = x.numel()
        grid = (1,)
        _std_all_kernel[grid](x, out, n, BLOCK=4096)
        return out
