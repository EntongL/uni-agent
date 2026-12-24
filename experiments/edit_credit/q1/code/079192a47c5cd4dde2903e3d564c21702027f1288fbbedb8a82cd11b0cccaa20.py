import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _polar_kernel(r_ptr, theta_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    rv = tl.load(r_ptr + offs)
    tv = tl.load(theta_ptr + offs)
    result = tl.complex(rv * tl.cos(tv), rv * tl.sin(tv))
    tl.store(out_ptr + offs, result)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        out = torch.empty(r.shape, dtype=torch.complex64, device=r.device)
        grid = (1,)
        _polar_kernel[grid](r, theta, out, BLOCK_SIZE=128)
        return out
