import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _polar_kernel(r_ptr, theta_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    rv = tl.load(r_ptr + offs)
    tv = tl.load(theta_ptr + offs)
    real_part = rv * tl.cos(tv)
    imag_part = rv * tl.sin(tv)
    # out_ptr is a pointer to the complex tensor's underlying float storage
    # cast to float pointer for individual element stores
    out_fptr = out_ptr.to(tl.pointer_type(tl.float32))
    tl.store(out_fptr + 2 * offs, real_part)
    tl.store(out_fptr + 2 * offs + 1, imag_part)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        out = torch.empty(r.shape, dtype=torch.complex64, device=r.device)
        # pass the complex tensor's underlying float storage
        raw = out.view(torch.float32).reshape(-1)
        grid = (1,)
        _polar_kernel[grid](r, theta, raw, BLOCK_SIZE=128)
        return out
