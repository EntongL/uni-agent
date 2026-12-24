import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _polar_kernel(r_ptr, theta_ptr, out_ptr,
                  N,
                  BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    r = tl.load(r_ptr + offs, mask=mask, other=0.0)
    th = tl.load(theta_ptr + offs, mask=mask, other=0.0)
    re = r * tl.cos(th)
    im = r * tl.sin(th)
    # complex64 memory layout: interleaved (real, imag) pairs
    tl.store(out_ptr + offs * 2, re, mask=mask)
    tl.store(out_ptr + offs * 2 + 1, im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        N = r.numel()
        r_flat = r.reshape(N).contiguous()
        theta_flat = theta.reshape(N).contiguous()

        # float buffer of shape (N, 2): [real, imag] per element -> complex64 (N,)
        buf = torch.empty(N, 2, device=r.device, dtype=r.dtype)
        BLOCK = 256
        grid = (triton.cdiv(N, BLOCK),)
        _polar_kernel[grid](r_flat, theta_flat, buf, N, BLOCK=BLOCK)
        out = buf.view(torch.complex64).reshape(r.shape)
        return out
