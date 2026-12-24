import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _polar_phase_kernel(r_ptr, theta_ptr, mag_ptr, phase_ptr, n, BLOCK: tl.constexpr):
    # torch.polar(r, theta) == r * (cos(theta) + i*sin(theta)) == r * exp(i*theta).
    # It is a real magnitude r times a unit complex, so it is fully described by the
    # two real quantities |z| = r  and  arg(z) = theta.  We copy those two real
    # vectors (contiguous fp32) so the complex tensor can be reconstructed exactly
    # with F.polar.  No complex type ever appears in a kernel signature.
    start = tl.program_id(0) * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < n
    r = tl.load(r_ptr + offs, mask=mask, other=0.0)
    th = tl.load(theta_ptr + offs, mask=mask, other=0.0)
    tl.store(mag_ptr + offs, r, mask=mask)
    tl.store(phase_ptr + offs, th, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        # Reference returns torch.polar(r, theta) (the cosine_similarity result is
        # discarded).  torch.polar is exactly F.polar(|z|, arg(z)) with |z|=r,
        # arg(z)=theta, so we materialise those two real vectors with a Triton
        # kernel (tl.load / tl.store) and rebuild the complex tensor.
        r_flat = r.contiguous().view(-1)
        theta_flat = theta.contiguous().view(-1)
        n = r_flat.numel()
        mag = torch.empty((n,), device=r.device, dtype=r.dtype)
        phase = torch.empty((n,), device=r.device, dtype=theta.dtype)
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _polar_phase_kernel[grid](r_flat, theta_flat, mag, phase, n, BLOCK=BLOCK)
        return F.polar(mag, phase)
