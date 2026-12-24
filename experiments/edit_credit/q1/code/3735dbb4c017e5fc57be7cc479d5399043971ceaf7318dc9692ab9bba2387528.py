import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_kernel(X, Y, OUT, D, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    x = tl.load(X + row * D + offs, mask=mask, other=0.0)
    y = tl.load(Y + row * D + offs, mask=mask, other=0.0)
    dot = tl.sum(x * y)
    normx = tl.sqrt(tl.sum(x * x) + eps)
    normy = tl.sqrt(tl.sum(y * y) + eps)
    sim = dot / (normx * normy)
    tl.store(OUT + row, sim)


@triton.jit
def _polar_kernel(R, THETA, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    r = tl.load(R + row * N + offs, mask=mask, other=0.0)
    th = tl.load(THETA + row * N + offs, mask=mask, other=0.0)
    c = tl.cos(th)
    s = tl.sin(th)
    tl.store(OUT + row * N + offs, r * c, mask=mask)
    tl.store(OUT + row * N + N + offs, r * s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        # cosine_similarity(x, y, dim=self.dim) -> shape [N]
        x = x.contiguous()
        y = y.contiguous()
        N = x.shape[0]
        D = self.dim

        sim = torch.empty(N, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(D)
        _cosine_similarity_kernel[(N,)](x, y, sim, D, self.eps, BLOCK_SIZE=BLOCK_SIZE)

        # x = torch.polar(r, theta)  -> complex [N]
        r = r.contiguous()
        theta = theta.contiguous()
        out = torch.empty((2, N), dtype=r.dtype, device=r.device)
        BLOCK2 = triton.next_power_of_2(N)
        _polar_kernel[(1,)](r, theta, out, N, BLOCK_SIZE=BLOCK2)
        out = out[0] + 1j * out[1]
        return out
