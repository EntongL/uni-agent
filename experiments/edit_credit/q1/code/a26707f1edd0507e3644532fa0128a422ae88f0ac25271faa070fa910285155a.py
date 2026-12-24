import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_reduce_kernel(
    X, S,
    Bz, C, D, H, W,
    HW, HWB, N, M,
    s0, s1, s2,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # pid0 -> (c, b) channel-batch unit; pid1 -> 512-tile index within that unit.
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    c = pid0 // Bz
    b = pid0 % Bz

    cb_src = ((c - s1) % C) * Bz + ((b - s0) % Bz)
    base = cb_src * N + pid1 * TILES

    off = tl.arange(0, TILES)
    acc1 = tl.zeros((TILES,), dtype=tl.float32)
    acc2 = tl.zeros((TILES,), dtype=tl.float32)

    for it in range(0, M):
        pos = base + it * TILES + off
        d = pos // HWB
        rem = pos % HWB
        hh = rem // W
        ww = rem % W
        dsrc = (d - s2) % D
        src = cb_src * N + ((dsrc * H + hh) * W + ww) * Bz + b
        v = tl.load(X + src).to(tl.float32)
        acc1 += v
        acc2 += v * v

    tl.store(S + c * 2 + 0, tl.sum(acc1, 0))
    tl.store(S + c * 2 + 1, tl.sum(acc2, 0))


@triton.jit
def _roll_norm_kernel(
    X, Y, G, Bb, S,
    Bz, C, D, H, W,
    HW, HWB, N, M,
    s0, s1, s2, eps, count,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    c = pid0 // Bz
    b = pid0 % Bz

    cb_src = ((c - s1) % C) * Bz + ((b - s0) % Bz)
    cb_dst = c * Bz + b
    base = cb_dst * N + pid1 * TILES

    ss = tl.load(S + c * 2 + 0)
    ss2 = tl.load(S + c * 2 + 1)
    mean = ss / count
    var = ss2 / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    g = tl.load(G + c)
    bb = tl.load(Bb + c)

    off = tl.arange(0, TILES)
    for it in range(0, M):
        pos = base + it * TILES + off
        d = pos // HWB
        rem = pos % HWB
        hh = rem // W
        ww = rem % W
        dsrc = (d - s2) % D
        src = cb_src * N + ((dsrc * H + hh) * W + ww) * Bz + b
        v = tl.load(X + src).to(tl.float32)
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

        N = Bz * D * H * W
        HW = H * W
        HWB = HW * Bz
        count = float(N)

        TILES = 512
        M = N // TILES

        grid = (Bz * C, M)
        _roll_reduce_kernel[grid](
            x, S, Bz, C, D, H, W, HW, HWB, N, M, s0, s1, s2,
            TILES=TILES, BLOCK=512,
        )
        _roll_norm_kernel[grid](
            x, y, g, b, S, Bz, C, D, H, W, HW, HWB, N, M, s0, s1, s2, eps, count,
            TILES=TILES, BLOCK=512,
        )
        return y
