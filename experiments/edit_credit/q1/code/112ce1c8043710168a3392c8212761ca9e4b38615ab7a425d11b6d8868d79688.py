import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _polar_kernel(r_ptr, theta_ptr, out_ptr, batch):
    row = tl.program_id(0)
    if row < batch:
        rv = tl.load(r_ptr + row)
        thv = tl.load(theta_ptr + row)
        real = rv * tl.cos(thv)
        imag = rv * tl.sin(thv)
        tl.store(out_ptr + row * 2, real)
        tl.store(out_ptr + row * 2 + 1, imag)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        batch = x.shape[0]
        out = torch.empty(batch * 2, dtype=torch.float32, device=x.device)
        _polar_kernel[(batch,)](r, theta, out, batch)
        return out.view(torch.complex64).reshape(batch)
