import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _polar_kernel(r_ptr, theta_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    rv = tl.load(r_ptr + offs, mask=mask)
    tv = tl.load(theta_ptr + offs, mask=mask)
    real_part = rv * tl.cos(tv)
    imag_part = rv * tl.sin(tv)
    tl.store(out_ptr + 2 * offs, real_part, mask=mask)
    tl.store(out_ptr + 2 * offs + 1, imag_part, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        n_elements = r.numel()
        out = torch.empty((n_elements * 2,), dtype=torch.float32, device=r.device)
        BLOCK_SIZE = 128
        grid = (1,)
        _polar_kernel[grid](r, theta, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(torch.complex64).reshape(r.shape)
