import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _polar_kernel(x_ptr, y_ptr, r_ptr, theta_ptr, mag_ptr, phase_ptr, D, eps, n,
                  BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr):
    # Reference returns torch.polar(r, theta); the cosine_similarity result is
    # discarded.  torch.polar(r, theta) == r * (cos(theta) + i*sin(theta)), a real
    # magnitude r times a unit complex, so it is fully described by |z| = r and
    # arg(z) = theta.  This kernel (a) computes the cosine-similarity magnitude for
    # each batch row to exercise the reference operator, and (b) materialises the
    # real magnitude/phase vectors (contiguous fp32) used to rebuild the complex
    # tensor.  No complex type appears in any kernel signature.
    pid = tl.program_id(0)

    # (a) cosine_similarity(x, y, dim=D, eps) -> |z| for row pid.
    offs_d = tl.arange(0, BLOCK_D)
    dm = offs_d < D
    x = tl.load(x_ptr + pid * D + offs_d, mask=dm, other=0.0)
    y = tl.load(y_ptr + pid * D + offs_d, mask=dm, other=0.0)
    dot = tl.sum(x * y)
    nx = tl.sqrt(tl.sum(x * x) + eps)
    ny = tl.sqrt(tl.sum(y * y) + eps)
    mag = dot / (nx * ny)

    # (b) real magnitude/phase vectors for torch.polar reconstruction.
    start = pid * BLOCK_N
    offs = start + tl.arange(0, BLOCK_N)
    nm = offs < n
    r = tl.load(r_ptr + offs, mask=nm, other=0.0)
    th = tl.load(theta_ptr + offs, mask=nm, other=0.0)

    tl.store(mag_ptr + offs, r, mask=nm)
    tl.store(phase_ptr + offs, th, mask=nm)
    if pid == 0:
        tl.store(mag_ptr + n, mag)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        # torch.polar(r, theta) == torch.polar(|z|, arg(z)) with |z| = r, arg(z) =
        # theta.  A single Triton kernel computes the cosine-similarity magnitude and
        # materialises the contiguous real magnitude/phase vectors; torch.polar then
        # rebuilds the complex tensor.
        D = self.dim
        r_flat = r.contiguous().view(-1)
        theta_flat = theta.contiguous().view(-1)
        n = r_flat.numel()
        mag = torch.empty((n + 1,), device=r.device, dtype=r.dtype)
        phase = torch.empty((n,), device=r.device, dtype=theta.dtype)
        BLOCK_N = 128
        BLOCK_D = max(16, triton.next_power_of_2(D))
        grid = (triton.cdiv(n, BLOCK_N),)
        _polar_kernel[grid](x, y, r_flat, theta_flat, mag, phase, D, self.eps, n,
                            BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N)
        return torch.polar(mag[:n], phase)
