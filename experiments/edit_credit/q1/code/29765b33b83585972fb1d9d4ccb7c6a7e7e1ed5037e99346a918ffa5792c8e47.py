import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(x_ptr, y_ptr, out_ptr, eps, xdim):
    pid = tl.program_id(0)
    cols = tl.arange(0, xdim)
    x = tl.load(x_ptr + pid * xdim + cols)
    y = tl.load(y_ptr + pid * xdim + cols)
    dot = tl.sum(x * y)
    nx = tl.sqrt(tl.sum(x * x))
    ny = tl.sqrt(tl.sum(y * y))
    denom = nx * ny + eps
    tl.store(out_ptr + pid, dot / denom)


@triton.jit
def _polar_kernel(r_ptr, theta_ptr, out_ptr):
    pid = tl.program_id(0)
    r = tl.load(r_ptr + pid)
    theta = tl.load(theta_ptr + pid)
    tl.store(out_ptr + pid, r * tl.exp(theta * 1j))


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        batch = x.shape[0]
        cs = torch.empty(batch, device=x.device, dtype=torch.float32)
        _cosine_kernel[(batch,)](x, y, cs, self.eps, self.dim)
        out = torch.empty(batch, device=x.device, dtype=torch.complex64)
        _polar_kernel[(batch,)](r, theta, out)
        return out
