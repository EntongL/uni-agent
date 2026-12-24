import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_stats_kernel(
    X, S,
    Bz, C, D, H, W, N,
    s0, s1, s2,
    BPT: tl.constexpr,
    BLK: tl.constexpr,
):
    c = tl.program_id(0)
    b = tl.program_id(1)

    c_src = (c - s1) % C
    b_src = (b - s0) % Bz
    cb = (c_src * Bz + b_src) * N

    base = cb + tl.arange(0, BLK)

    nsum = tl.zeros((BLK,), dtype=X.dtype.element_ty)
    sqsum = tl.zeros((BLK,), dtype=X.dtype.element_ty)

    for it in range(0, BPT):
        off = base + it * BLK
        d = off // (H * W)
        rem = off % (H * W)
        h = rem // W
        w = rem % W
        d_src = (d - s2) % D
        src = cb + ((d_src * H + h) * W + w)
        v = tl.load(X + src)
        nsum += v
        sqsum += v * v

    # single-axis reduction to a scalar (Triton tl.sum takes one axis)
    n = tl.sum(nsum, 0)
    sq = tl.sum(sqsum, 0)
    tl.store(S + c * 2 + 0, n)
    tl.store(S + c * 2 + 1, sq)


@triton.jit
def _roll_norm_kernel(
    X, Y, G, Bb, S,
    Bz, C, D, H, W, N,
    s0, s1, s2, eps, count,
    BPT: tl.constexpr,
    BLK: tl.constexpr,
):
    c = tl.program_id(0)
    b = tl.program_id(1)

    c_src = (c - s1) % C
    b_src = (b - s0) % Bz
    cb_src = (c_src * Bz + b_src) * N
    cb_dst = (c * Bz + b) * N

    ss = tl.load(S + c * 2 + 0)
    ss2 = tl.load(S + c * 2 + 1)
    mean = ss / count
    var = ss2 / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    g = tl.load(G + c)
    bb = tl.load(Bb + c)

    base = cb_dst + tl.arange(0, BLK)
    for it in range(0, BPT):
        off = base + it * BLK
        d = off // (H * W)
        rem = off % (H * W)
        h = rem // W
        w = rem % W
        d_src = (d - s2) % D
        src = cb_src + ((d_src * H + h) * W + w)
        v = tl.load(X + src)
        y = (v - mean) * rstd * g + bb
        tl.store(Y + off, y)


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

        N = Bz * D * H * W
        count = float(N)

        BLK = 1024
        BPT = N // BLK

        grid_s = (C, Bz)
        _roll_stats_kernel[grid_s](
            x, S, Bz, C, D, H, W, N, s0, s1, s2,
            BPT=BPT, BLK=BLK,
        )
        grid_n = (C, Bz)
        _roll_norm_kernel[grid_n](
            x, y, g, b, S, Bz, C, D, H, W, N, s0, s1, s2, eps, count,
            BPT=BPT, BLK=BLK,
        )
        return y
