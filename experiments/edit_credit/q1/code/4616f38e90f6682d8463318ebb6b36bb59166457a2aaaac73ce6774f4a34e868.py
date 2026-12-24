import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(X, Out, N, BLOCK: tl.constexpr):
    total = tl.zeros((BLOCK,), dtype=tl.float64)
    total_sq = tl.zeros((BLOCK,), dtype=tl.float64)
    count = tl.zeros((BLOCK,), dtype=tl.float64)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        vals = tl.load(X + offs, mask=mask, other=0.0).to(tl.float64)
        total += vals
        total_sq += vals * vals
        count += mask.to(tl.float64)
    s_total = tl.sum(total)
    s_sq = tl.sum(total_sq)
    s_count = tl.sum(count)
    mean = s_total / s_count
    var = s_sq / s_count - mean * mean
    std = tl.sqrt(var)
    one = tl.ones((BLOCK,), dtype=tl.float32)
    all_val = tl.min(tl.where(std > 0.0, one, 0.0))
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
