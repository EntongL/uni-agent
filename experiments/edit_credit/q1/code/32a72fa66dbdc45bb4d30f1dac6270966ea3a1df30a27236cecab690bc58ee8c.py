import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def polar_kernel(R, Theta, OutReal, OutImag, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    r = tl.load(R + offs, mask=mask)
    th = tl.load(Theta + offs, mask=mask)
    tl.store(OutReal + offs, r * tl.cos(th), mask=mask)
    tl.store(OutImag + offs, r * tl.sin(th), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        n = r.numel()
        real = torch.empty(r.shape, dtype=r.dtype, device=r.device)
        imag = torch.empty(r.shape, dtype=r.dtype, device=r.device)
        blk = max(16, triton.next_power_of_2(n))
        polar_kernel[(1,)](r, theta, real, imag, n, BLOCK=blk)
        return torch.complex(real, imag)
