import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _polar_kernel(r_ptr, theta_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    r = tl.load(r_ptr + offs, mask=mask)
    theta = tl.load(theta_ptr + offs, mask=mask)
    real = r * tl.cos(theta)
    imag = r * tl.sin(theta)
    tl.store(out_ptr + offs, real, mask=mask)
    tl.store(out_ptr + N + offs, imag, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        out = torch.empty((r.shape[0], 2), device=r.device, dtype=r.dtype)
        BLOCK = 128
        N = r.shape[0]
        grid = ((N + BLOCK - 1) // BLOCK,)
        _polar_kernel[grid](r, theta, out, N, BLOCK=BLOCK)
        return out
