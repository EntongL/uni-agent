import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(Xp, Yp, Rp, Ip,
                       N, M,
                       BLOCK_SIZE: tl.constexpr):
    # torch.triu(x, diagonal=1): keep strictly upper triangle (j > i), zero elsewhere.
    # torch.polar(A, B) = A*cos(B) + i*A*sin(B)  (first arg used directly, NOT abs).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (N * M)
    i = offs // M
    j = offs % M
    keep = (j > i)
    x = tl.load(Xp + offs, mask=mask & keep, other=0.0)
    y = tl.load(Yp + offs, mask=mask, other=0.0)
    c = tl.cos(y)
    s = tl.sin(y)
    re = x * c
    im = x * s
    tl.store(Rp + offs, re, mask=mask)
    tl.store(Ip + offs, im, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super(ModelNew, self).__init__()
        self.size = size

    def forward(self, x, y):
        N, M = x.shape
        total = N * M
        re = torch.empty((N, M), device=x.device, dtype=x.dtype)
        im = torch.empty((N, M), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 16
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _triu_polar_kernel[grid](x, y, re, im, N, M, BLOCK_SIZE=BLOCK_SIZE)
        out = torch.empty((N, M), device=x.device, dtype=torch.complex64)
        out.real.copy_(re)
        out.imag.copy_(im)
        return out
