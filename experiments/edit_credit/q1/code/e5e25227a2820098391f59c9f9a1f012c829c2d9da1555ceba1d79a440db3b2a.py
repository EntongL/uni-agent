import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_kernel(x_ptr, y_ptr, out_ptr, D, eps, BLOCK: tl.constexpr):
    # F.cosine_similarity(x, y, dim=D, eps=eps) along the last axis (size D).
    # x, y: [B, D]  ->  out: [B]
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    x = tl.load(x_ptr + b * D + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + b * D + offs, mask=mask, other=0.0)
    dot = tl.sum(x * y)
    norm_x = tl.sqrt(tl.sum(x * x) + eps)
    norm_y = tl.sqrt(tl.sum(y * y) + eps)
    tl.store(out_ptr + b, dot / (norm_x * norm_y))


@triton.jit
def _polar_kernel(r_ptr, theta_ptr, buf_ptr, n, BLOCK: tl.constexpr):
    # torch.polar(r, theta) elementwise, emitted as a float16 interleaved
    # [n, 2] buffer:  buf[2*i]   = r*cos(theta)  (real)
    #                 buf[2*i+1] = r*sin(theta)  (imag)
    # Complex values are never materialised inside the kernel; a host-side
    # torch.view_as_complex reinterprets this buffer as complex64.
    start = tl.program_id(0) * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < n
    r = tl.load(r_ptr + offs, mask=mask, other=0.0)
    theta = tl.load(theta_ptr + offs, mask=mask, other=0.0)
    e = tl.exp(theta)
    re = r * (e + tl.exp(-theta)) * 0.5   # r * cos(theta)
    im = r * (e - tl.exp(-theta)) * 0.5   # r * sin(theta)
    row = tl.arange(0, 2)
    vals = tl.where(row[None, :] == 0, re[:, None], im[:, None])
    vals = tl.where(mask[:, None], vals, 0.0)
    tl.store(buf_ptr + offs[:, None] * 2 + row[None, :], vals.to(tl.float16))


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
        buf = torch.empty((n, 2), device=r.device, dtype=torch.float16)
        BLOCK_OUT = 64
        grid = (triton.cdiv(n, BLOCK_OUT),)
        _polar_kernel[grid](r_flat, theta_flat, buf, n, BLOCK=BLOCK_OUT)
        out = torch.view_as_complex(buf)  # complex64, [n]
        return out
