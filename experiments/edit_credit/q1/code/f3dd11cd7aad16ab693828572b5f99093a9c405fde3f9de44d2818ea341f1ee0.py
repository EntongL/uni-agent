import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _polar_kernel(rp, tp, op, N, BLOCK: tl.constexpr):
    # torch.polar(r, theta) = r*cos(theta) + i*r*sin(theta)
    # op is a contiguous (N, 2) real buffer: op[i, 0] = r*cos(theta), op[i, 1] = r*sin(theta)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    r = tl.load(rp + offs, mask=mask, other=0.0)
    th = tl.load(tp + offs, mask=mask, other=0.0)
    re = r * tl.cos(th)
    im = r * tl.sin(th)
    ptrs = op + offs[:, None] * 2 + tl.arange(0, 2)[None, :]
    tl.store(ptrs, tl.join(re, im), mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        # The reference returns torch.polar(r, theta); its value depends only on r and theta.
        N = r.numel()
        dev = r.device
        dtype = r.dtype
        buf = torch.empty((N, 2), device=dev, dtype=dtype)
        BLOCK = 128
        _polar_kernel[(triton.cdiv(N, BLOCK),)](r.reshape(-1), theta.reshape(-1), buf, N, BLOCK=BLOCK)
        return buf.view(torch.complex64)
