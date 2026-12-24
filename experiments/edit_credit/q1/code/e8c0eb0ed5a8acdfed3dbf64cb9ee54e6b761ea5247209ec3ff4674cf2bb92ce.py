import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _polar_kernel(r_ptr, theta_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    r = tl.load(r_ptr + offs, mask=mask, other=0.0)
    theta = tl.load(theta_ptr + offs, mask=mask, other=0.0)
    real = r * tl.cos(theta)
    imag = r * tl.sin(theta)
    # out_ptr is a float32 buffer of size 2*N; view as complex64
    tl.store(out_ptr + 2 * offs, real, mask=mask)
    tl.store(out_ptr + 2 * offs + 1, imag, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        N = r.shape[0]
        buf = torch.empty(2 * N, dtype=torch.float32, device=r.device)
        BLOCK = 128
        grid = (triton.cdiv(N, BLOCK),)
        _polar_kernel[grid](r, theta, buf, N, BLOCK=BLOCK)
        return buf.view(torch.complex64)
