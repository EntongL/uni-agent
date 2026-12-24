import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _polar_kernel(r_ptr, theta_ptr, out_real_ptr, out_imag_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    rv = tl.load(r_ptr + offs, mask=mask)
    tv = tl.load(theta_ptr + offs, mask=mask)
    tl.store(out_real_ptr + offs, rv * tl.cos(tv), mask=mask)
    tl.store(out_imag_ptr + offs, rv * tl.sin(tv), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        real_out = torch.empty(r.shape, dtype=torch.float32, device=r.device)
        imag_out = torch.empty(r.shape, dtype=torch.float32, device=r.device)
        n_elements = r.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _polar_kernel[grid](r, theta, real_out, imag_out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return torch.complex(real_out, imag_out)
