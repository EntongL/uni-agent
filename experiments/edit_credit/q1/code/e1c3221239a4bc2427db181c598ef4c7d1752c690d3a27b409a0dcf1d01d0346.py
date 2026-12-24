import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_log2_kernel(X, Y, OUT, z_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    z = tl.load(z_ptr)
    xv = tl.load(X + offs, mask=mask)
    yv = tl.load(Y + offs, mask=mask)
    m = tl.minimum(xv, yv)
    res = tl.log2(m + z)
    tl.store(OUT + offs, res, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, z):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)
        if torch.is_tensor(z):
            zt = z.contiguous()
        else:
            zt = torch.tensor(float(z), device=x.device)
        N = x.numel()
        BLOCK_SIZE = 1024
        if BLOCK_SIZE > N:
            BLOCK_SIZE = _next_pow2(max(1, N))
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _min_log2_kernel[grid](x, y, out, zt, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
