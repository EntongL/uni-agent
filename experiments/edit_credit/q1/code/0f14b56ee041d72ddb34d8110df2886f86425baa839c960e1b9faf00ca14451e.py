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
    tl.store(out_ptr + 2 * offs, real_part)
    tl.store(out_ptr + 2 * offs + 1, imag_part)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        n_elements = r.numel()
        out_float = torch.empty(n_elements * 2, dtype=torch.float32, device=r.device)
        grid = (1,)
        _polar_kernel[grid](r, theta, out_float, BLOCK_SIZE=128)
        out = torch.view_as_complex(out_float.reshape(n_elements, 2)).reshape(r.shape)
        return out
