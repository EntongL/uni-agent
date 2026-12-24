import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(X, Y, OUT, N, BLOCK: tl.constexpr):
    total = tl.num_programs(0)
    pid = tl.program_id(0)
    acc = 0.0
    count = 0.0
    nprog = total
    # loop tiles across the flattened element range
    i = pid * BLOCK
    while i < N:
        offs = i + tl.arange(0, BLOCK)
        mask = offs < N
        xv = tl.load(X + offs, mask=mask, other=0.0)
        yv = tl.load(Y + offs, mask=mask, other=0.0)
        xr = tl.maximum(xv, 0.0)
        d = xr - yv
        acc += tl.sum(d * d)
        count += tl.sum(mask.to(d.dtype))
        i += nprog * BLOCK
    tl.store(OUT, acc / count)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty((), device=x.device, dtype=x.dtype)
        n = x.numel()
        block = _next_pow2(n)
        if block > 65535:
            block = 65536
        grid = (1,)
        _relu_mse_kernel[grid](x, y, out, n, BLOCK=block)
        return out
