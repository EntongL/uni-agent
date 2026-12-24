import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_kernel(x_ptr, y_ptr, out_ptr,
                              D: tl.constexpr,
                              BLOCK_D: tl.constexpr,
                              eps):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    xp = x_ptr + row * D + offs
    yp = y_ptr + row * D + offs
    a = tl.load(xp, mask=mask, other=0.0)
    b = tl.load(yp, mask=mask, other=0.0)
    a2 = tl.sum(a * a, axis=0)
    b2 = tl.sum(b * b, axis=0)
    ab = tl.sum(a * b, axis=0)
    denom = tl.sqrt(a2) * tl.sqrt(b2) + eps
    sim = ab / denom
    tl.store(out_ptr + row, sim)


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
    tl.store(out_ptr + offs * 2, re, mask=mask)
    tl.store(out_ptr + offs * 2 + 1, im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        batch_size = x.shape[0]
        D = x.shape[self.dim]
        x_flat = x.reshape(batch_size, D)
        y_flat = y.reshape(batch_size, D)

        sim = torch.empty(batch_size, device=x.device, dtype=x.dtype)
        BLOCK_D = triton.next_power_of_2(max(1, D))
        _cosine_similarity_kernel[(batch_size,)](
            x_flat, y_flat, sim,
            D=D, BLOCK_D=BLOCK_D, eps=self.eps,
        )

        out = torch.empty(batch_size, 2, device=r.device, dtype=r.dtype)
        N = r.numel()
        BLOCK = 256
        grid = (triton.cdiv(N, BLOCK),)
        _polar_kernel[grid](r, theta, out, N, BLOCK=BLOCK)
        return out
