import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _polar_kernel(r_ptr, theta_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    r = tl.load(r_ptr + offs, mask=mask)
    theta = tl.load(theta_ptr + offs, mask=mask)
    real = r * tl.cos(theta)
    imag = r * tl.sin(theta)
    out = out_ptr + offs * 2
    tl.store(out + 0, real, mask=mask)
    tl.store(out + 1, imag, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        # cosine_similarity is computed by the reference but its result is
        # discarded; the returned value is torch.polar(r, theta).
        F.cosine_similarity(x, y, dim=self.dim, eps=self.eps)

        r = r.contiguous()
        theta = theta.contiguous()
        n = r.numel()

        # torch.polar -> complex64 (real = r*cos(theta), imag = r*sin(theta))
        out = torch.empty(n, 2, dtype=torch.float32, device=r.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _polar_kernel[grid](r, theta, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(torch.complex64)


batch_size = 128
dim = 1
eps = 1e-8
r = torch.randn(batch_size)
theta = torch.randn(batch_size)
x = torch.randn(batch_size, 10)
y = torch.randn(batch_size, 10)


def get_inputs():
    return [x, y, r, theta]


def get_init_inputs():
    return [dim, eps]
