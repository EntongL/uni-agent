import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _polar_kernel(R, THETA, OUT, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    r = tl.load(R + offs, mask=mask, other=0.0)
    th = tl.load(THETA + offs, mask=mask, other=0.0)
    c = tl.cos(th)
    s = tl.sin(th)
    tl.store(OUT + offs, r * c, mask=mask)
    tl.store(OUT + N + offs, r * s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        # torch.polar(r, theta) -> complex tensor: real = r*cos(theta), imag = r*sin(theta)
        r = r.contiguous()
        theta = theta.contiguous()
        N = r.shape[0]
        # contiguous complex tensor: element i = [real_i, imag_i] in the same dtype
        out = torch.empty((2 * N,), dtype=r.dtype, device=r.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _polar_kernel[(1,)](r, theta, out, N, BLOCK_SIZE=BLOCK_SIZE)
        out = out.view(torch.complex64 if r.dtype == torch.float32 else torch.complex128)
        out = out.view(N)
        return out
