import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(Xp, Wp, Pp, HW, TILE: tl.constexpr):
    # grid (B*C,): one contiguous HW row per program; P[b,c,:]=PReLU(X[b,c,:])
    pid = tl.program_id(0)
    base = pid * HW
    wc = tl.load(Wp)
    off = tl.arange(0, TILE)
    m = off < HW
    x = tl.load(Xp + base + off, mask=m, other=0.0)
    y = x * wc + tl.minimum(x, 0.0) * (1.0 - wc)
    tl.store(Pp + base + off, y, mask=m)


@triton.jit
def _sqnorm_kernel(Pp, Np, HW, TILE: tl.constexpr):
    # grid (B*C,): N[b,c] = sum_h P[b,c,h]^2  (HW contiguous, single 1024 load)
    pid = tl.program_id(0)
    base = pid * HW
    off = tl.arange(0, TILE)
    m = off < HW
    p = tl.load(Pp + base + off, mask=m, other=0.0)
    tl.store(Np + pid, tl.sum(p * p))


@triton.jit
def _normout_kernel(Pp, Np, Op, HW, TILE: tl.constexpr):
    # grid (B*C,): out[b,c,:] = P[b,c,:] / sqrt(N[b,c]+eps)
    pid = tl.program_id(0)
    base = pid * HW
    off = tl.arange(0, TILE)
    m = off < HW
    n = tl.load(Np + pid)
    inv = 1.0 / tl.sqrt(n + 1e-12)
    p = tl.load(Pp + base + off, mask=m, other=0.0)
    tl.store(Op + base + off, p * inv, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.weight = nn.Parameter(torch.full((num_parameters,), init, dtype=torch.float32))

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        P = torch.empty_like(x)
        N = torch.empty((B * C,), dtype=x.dtype, device=x.device)
        out = torch.empty_like(x)
        T = triton.next_power_of_2(HW)
        g = (B * C,)
        _prelu_kernel[g](x, self.weight, P, HW, TILE=T)
        _sqnorm_kernel[g](P, N, HW, TILE=T)
        _normout_kernel[g](P, N, out, HW, TILE=T)
        return out
