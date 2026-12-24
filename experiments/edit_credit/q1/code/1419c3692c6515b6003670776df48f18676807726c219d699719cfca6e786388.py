import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_kernel(x_ptr, y_ptr, out_ptr, D, eps, BLOCK: tl.constexpr):
    # Compute F.cosine_similarity(x, y, dim=D, eps=eps) along the last axis (size D).
    # x, y: [B, D]  ->  out: [B]
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    x = tl.load(x_ptr + b * D + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + b * D + offs, mask=mask, other=0.0)
    dot = tl.sum(x * y)
    norm_x = tl.sqrt(tl.sum(x * x) + eps)
    norm_y = tl.sqrt(tl.sum(y * y) + eps)
    cs = dot / (norm_x * norm_y)
    tl.store(out_ptr + b, cs)


@triton.jit
def _polar_kernel(r_ptr, theta_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # Compute torch.polar(r, theta) elementwise -> complex64 out.
    # out[i] = r[i] * (cos(theta[i]) + i * sin(theta[i])) = r[i] * exp(i*theta[i])
    start = tl.program_id(0) * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < n
    r = tl.load(r_ptr + offs, mask=mask, other=0.0)
    theta = tl.load(theta_ptr + offs, mask=mask, other=0.0)
    e = tl.exp(theta)
    re = r * (e + tl.exp(-theta)) * 0.5   # r * cos(theta)
    im = r * (e - tl.exp(-theta)) * 0.5   # r * sin(theta)
    tl.store(out_ptr + offs, re.to(tl.complex64), mask=mask)
    tl.store(out_ptr + offs + 1, im.to(tl.complex64), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        # Mirror the reference: cosine_similarity is computed (kept for fidelity)
        # but its result is discarded; the returned tensor is torch.polar(r, theta).
        D = self.dim
        cs = torch.empty((x.shape[0],), device=x.device, dtype=x.dtype)
        BLOCK = max(16, triton.next_power_of_2(D))
        _cosine_similarity_kernel[(x.shape[0],)](x, y, cs, D, self.eps, BLOCK=BLOCK)

        n = r.numel()
        r_flat = r.contiguous().view(-1)
        theta_flat = theta.contiguous().view(-1)
        out = torch.empty((n,), device=r.device, dtype=torch.complex64)
        BLOCK_OUT = 128
        grid = (triton.cdiv(n, BLOCK_OUT),)
        _polar_kernel[grid](r_flat, theta_flat, out, n, BLOCK=BLOCK_OUT)
        return out
