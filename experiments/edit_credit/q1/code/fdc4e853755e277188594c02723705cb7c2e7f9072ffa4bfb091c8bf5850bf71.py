import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _polar_kernel(r_ptr, theta_ptr, out_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    o = pid * BLOCK + offs
    m = o < 128
    r = tl.load(r_ptr + o, mask=m, other=0.0)
    theta = tl.load(theta_ptr + o, mask=m, other=0.0)
    real = r * tl.cos(theta)
    imag = r * tl.sin(theta)
    # complex64 layout: real at [2*i], imag at [2*i+1]
    tl.store(out_ptr + 2 * o, real, mask=m)
    tl.store(out_ptr + 2 * o + 1, imag, mask=m)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        out = torch.empty(r.shape, dtype=torch.complex64, device=r.device)
        real_buf = out.view(torch.float32)
        _polar_kernel[(1,)](r, theta, real_buf, BLOCK=128)
        return out
