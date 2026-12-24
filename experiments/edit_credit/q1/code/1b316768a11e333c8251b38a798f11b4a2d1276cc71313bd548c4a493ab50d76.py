import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_stats_kernel(
    X, S,
    Bz, C, D, H, W,
    HW, HWB, N,
    s0, s1, s2,
    M,
    VEC: tl.constexpr,
):
    c = tl.program_id(0)
    b = tl.program_id(1)
    t = tl.program_id(2)

    cb_src = ((c - s1) % C) * Bz + ((b - s0) % Bz)
    base = cb_src * N + t * VEC

    acc1 = tl.zeros((VEC,), dtype=tl.float32)
    acc2 = tl.zeros((VEC,), dtype=tl.float32)
    for it in range(0, M):
        pos = base + it * VEC
        v = tl.load(X + pos)
        v = v.to(tl.float32)
        acc1 += v
        acc2 += v * v
    tl.store(S + c * 2 + 0, tl.sum(acc1, 0))
    tl.store(S + c * 2 + 1, tl.sum(acc2, 0))


@triton.jit
def _roll_norm_kernel(
    X, Y, G, Bb, S,
    Bz, C, D, H, W,
    HW, HWB, N,
    s0, s1, s2, eps, count,
    M,
    VEC: tl.constexpr,
):
    c = tl.program_id(0)
    b = tl.program_id(1)
    t = tl.program_id(2)

    cb_src = ((c - s1) % C) * Bz + ((b - s0) % Bz)
    cb_dst = c * Bz + b
    base = cb_dst * N + t * VEC

    ss = tl.load(S + c * 2 + 0)
    ss2 = tl.load(S + c * 2 + 1)
    mean = ss / count
    var = ss2 / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    g = tl.load(G + c)
    bb = tl.load(Bb + c)

    off = tl.arange(0, VEC)
    for it in range(0, M):
        pos = base + it * VEC + off
        d = pos // HWB
        rem = pos % HWB
        hh = rem // W
        ww = rem % W
        dsrc = (d - s2) % D
        src = cb_src * N + ((dsrc * H + hh) * W + ww) * Bz + b
        v = tl.load(X + src)
        v = v.to(tl.float32)
        y = (v - mean) * rstd * g + bb
        tl.store(Y + pos, y)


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

        y = torch.empty_like(x)
        S = torch.zeros(2 * C, device=x.device, dtype=torch.float32)

        HW = H * W
        HWB = HW * Bz
        N = Bz * D * H * W
        count = float(N)

        CB = Bz * C
        VEC = 128
        nt = N // VEC
        nt = min(nt, 65535 // CB)
        M = N // (VEC * nt)
        if nt * M < N:
            nt += 1

        grid = (C, Bz, nt)
        _roll_stats_kernel[grid](
            x, S, Bz, C, D, H, W, HW, HWB, N, s0, s1, s2, M, VEC=VEC,
        )
        _roll_norm_kernel[grid](
            x, y, g, b, S, Bz, C, D, H, W, HW, HWB, N,
            s0, s1, s2, eps, count, M, VEC=VEC,
        )
        return y
