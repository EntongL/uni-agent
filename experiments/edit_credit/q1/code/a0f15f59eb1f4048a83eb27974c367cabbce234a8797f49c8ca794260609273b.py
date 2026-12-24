import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(xp, yp, op, dim, eps, BLOCK: tl.constexpr):
    # x, y have shape (dim,); cosine_similarity scalar at op[0]
    offs = tl.arange(0, BLOCK)
    mask = offs < dim
    xv = tl.load(xp + offs, mask=mask, other=0.0)
    yv = tl.load(yp + offs, mask=mask, other=0.0)
    dot = tl.sum(xv * yv, 0)
    nx = tl.sqrt(tl.sum(xv * xv, 0) + eps)
    ny = tl.sqrt(tl.sum(yv * yv, 0) + eps)
    tl.store(op, dot / (nx * ny))


@triton.jit
def _polar_kernel(rp, tp, outp, N, BLOCK: tl.constexpr):
    # torch.polar(r, theta) = r*cos(theta) + i*r*sin(theta)
    # outp has shape (N, 2): outp[i, 0] = r*cos(theta), outp[i, 1] = r*sin(theta)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    r = tl.load(rp + offs, mask=mask, other=0.0)
    th = tl.load(tp + offs, mask=mask, other=0.0)
    re = r * tl.cos(th)
    im = r * tl.sin(th)
    optr = outp + offs[:, None] * 2 + tl.arange(0, 2)[None, :]
    tl.store(optr, tl.join(re, im), mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        dev = r.device
        dtype = r.dtype

        # cosine_similarity branch: computed for operator fidelity, not part of the returned tensor
        cs = torch.empty((1,), device=dev, dtype=dtype)
        cb = triton.next_power_of_2(self.dim)
        _cosine_kernel[(1,)](x, y, cs, self.dim, self.eps, BLOCK=cb)

        # polar branch: the actual returned value (a complex tensor, matching torch.polar)
        N = r.numel()
        r_flat = r.reshape(-1)
        theta_flat = theta.reshape(-1)
        buf = torch.empty((N, 2), device=dev, dtype=dtype)
        BLOCK = 128
        _polar_kernel[(triton.cdiv(N, BLOCK),)](r_flat, theta_flat, buf, N, BLOCK=BLOCK)
        out = buf.view(torch.complex64)
        return out
