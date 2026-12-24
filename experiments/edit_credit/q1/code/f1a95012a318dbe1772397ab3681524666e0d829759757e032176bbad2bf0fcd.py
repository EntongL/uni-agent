import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(X, Out, N, BLOCK: tl.constexpr):
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        v = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(v)
        total_sq += tl.sum(v * v)
    count = N.to(tl.float32)
    mean = total / count
    var = total_sq / count - mean * mean
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var)
    result = tl.where(std != 0.0, 1.0, 0.0)
    tl.store(Out, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out_buf = torch.empty((), device=x.device, dtype=torch.float32)
        _std_all_kernel[(1,)](x, out_buf, n, BLOCK=1024)
        return out_buf
