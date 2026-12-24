import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stats_kernel(
    X, S,
    Bz, C, D, H, W, N,
    s0, s1, s2,
    NBT, NT: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_t = tl.program_id(1)
    c = pid_c * NT + tl.arange(0, NT)

    n = pid_t * NBT + tl.arange(0, NBT)
    c_off = c[:, None] * N

    w = n % W
    h = (n // W) % H
    d = (n // (W * H)) % D
    b = n // (W * H * D)

    w_src = (w - s2) % W
    h_src = (h - s1) % H
    d_src = (d - s0) % D
    b_src = (b - s0) % Bz

    n_src = (b_src * D + d_src) * H * W + h_src * W + w_src
    src = c_off + n_src[None, :]

    v = tl.load(X + src)
    tl.atomic_add(S + c * 2 + 0, tl.sum(v, 1))
    tl.atomic_add(S + c * 2 + 1, tl.sum(v * v, 1))


@triton.jit
def _norm_kernel(
    X, Y, G, Bb, S,
    Bz, C, D, H, W, N,
    s0, s1, s2, eps, count,
    NBT, NT: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_t = tl.program_id(1)
    c = pid_c * NT + tl.arange(0, NT)

    n = pid_t * NBT + tl.arange(0, NBT)
    c_off = c[:, None] * N

    w = n % W
    h = (n // W) % H
    d = (n // (W * H)) % D
    b = n // (W * H * D)

    w_src = (w - s2) % W
    h_src = (h - s1) % H
    d_src = (d - s0) % D
    b_src = (b - s0) % Bz

    n_src = (b_src * D + d_src) * H * W + h_src * W + w_src
    src = c_off + n_src[None, :]
    dst = c_off + n[None, :]

    ss = tl.load(S + c * 2 + 0)
    ss2 = tl.load(S + c * 2 + 1)
    mean = ss / count
    var = ss2 / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    g = tl.load(G + c)
    bb = tl.load(Bb + c)

    v = tl.load(X + src)
    y = (v - mean[:, None]) * rstd[:, None] * g[:, None] + bb[:, None]
    tl.store(Y + dst, y)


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

        count = Bz * D * H * W
        N = Bz * D * H * W

        NBT = 1024
        NT = 8
        ntile = (N + NBT - 1) // NBT
        grid = (C // NT, ntile)
        _stats_kernel[grid](
            x, S, Bz, C, D, H, W, N, s0, s1, s2,
            NBT=NBT, NT=NT,
        )
        _norm_kernel[grid](
            x, y, g, b, S, Bz, C, D, H, W, N, s0, s1, s2, eps, count,
            NBT=NBT, NT=NT,
        )
        return y
