import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(X, Y, OUT, N, BLOCK: tl.constexpr):
    nprog = tl.num_programs(0)
    pid = tl.program_id(0)
    acc = 0.0
    count = 0.0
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


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty((), device=x.device, dtype=x.dtype)
        n = x.numel()
        block = 1024
        grid = (256,)
        _relu_mse_kernel[grid](x, y, out, n, BLOCK=block)
        return out
