import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stats_kernel(
    XP, S,
    Bz, C, D, H, W, N, M,
    VEC: tl.constexpr,
):
    c = tl.program_id(0)
    b = tl.program_id(1)
    off = tl.arange(0, VEC)
    acc1 = tl.zeros((VEC,), dtype=tl.float32)
    acc2 = tl.zeros((VEC,), dtype=tl.float32)
    base = (c * Bz + b) * N
    for r in tl.range(0, M):
        v = tl.load(XP + base + r * VEC + off).to(tl.float32)
        acc1 += v
        acc2 += v * v
    tl.store(S + c * 2 + 0, tl.sum(acc1, 0))
    tl.store(S + c * 2 + 1, tl.sum(acc2, 0))


@triton.jit
def _norm_kernel(
    XP, YP, G, Bb, S,
    Bz, C, D, H, W, N, M,
    eps, count,
    VEC: tl.constexpr,
):
    c = tl.program_id(0)
    b = tl.program_id(1)
    off = tl.arange(0, VEC)
    base = (c * Bz + b) * N
    ss = tl.load(S + c * 2 + 0)
    ss2 = tl.load(S + c * 2 + 1)
    mean = ss / count
    var = ss2 / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    g = tl.load(G + c)
    bb = tl.load(Bb + c)
    for r in tl.range(0, M):
        idx = base + r * VEC + off
        v = tl.load(XP + idx).to(tl.float32)
        y = (v - mean) * rstd * g + bb
        tl.store(YP + idx, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.num_features = num_features
        self.roll_amount = shift_amount
        self.bn = nn.BatchNorm3d(num_features)

    def forward(self, x):
        Bz, C, D, H, W = x.shape
        s0 = self.roll_amount % Bz
        s1 = self.roll_amount % C
        s2 = self.roll_amount % D
        eps = self.bn.eps
        g = self.bn.weight
        b = self.bn.bias

        x_t = x.permute(2, 3, 4, 0, 1).contiguous()
        xp = x_t.roll(s2, 0).roll(s0, 1).roll(s1, 2)
        y_t = torch.empty_like(xp)
        S = torch.zeros(2 * C, device=x.device, dtype=torch.float32)

        N = Bz * D * H * W
        count = float(N)
        VEC = 128
        M = N // VEC
        CB = Bz * C

        grid = (C, Bz)
        _stats_kernel[grid](xp, S, Bz, C, D, H, W, N, M, VEC=VEC)
        _norm_kernel[grid](xp, y_t, g, b, S, Bz, C, D, H, W, N, M, eps, count, VEC=VEC)

        y = y_t.permute(3, 4, 0, 1, 2).contiguous()
        return y
