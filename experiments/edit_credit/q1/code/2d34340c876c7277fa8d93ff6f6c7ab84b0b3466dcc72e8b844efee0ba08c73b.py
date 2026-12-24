import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stats_kernel(
    X, S,
    Bz, C, D, H, W,
    s0, s1, s2,
    BH: tl.constexpr, BW: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    bbase = Bz * C * D * H * W
    cbase_b = C * Bz
    dbase = D * H * W

    c = pid_bc % C
    b = pid_bc // C

    b_src = (b - s0) % Bz
    c_src = (c - s1) % C

    h = pid_h * BH + tl.arange(0, BH)
    w = pid_w * BW + tl.arange(0, BW)
    hw_off = h[:, None] * W + w[None, :]

    acc_s = 0.0
    acc_s2 = 0.0
    for d in tl.range(D):
        d_src = (d - s2) % D
        base = b_src * bbase + c_src * cbase_b + d_src * dbase + hw_off
        v = tl.load(X + base)
        acc_s += tl.sum(v)
        acc_s2 += tl.sum(v * v)
    tl.atomic_add(S + c * 2 + 0, acc_s)
    tl.atomic_add(S + c * 2 + 1, acc_s2)


@triton.jit
def _norm_kernel(
    X, Y, G, Bb, S,
    Bz, C, D, H, W,
    s0, s1, s2, eps, count,
    BH: tl.constexpr, BW: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    bbase = Bz * C * D * H * W
    cbase_b = C * Bz
    dbase = D * H * W

    c = pid_bc % C
    b = pid_bc // C

    b_src = (b - s0) % Bz
    c_src = (c - s1) % C

    h = pid_h * BH + tl.arange(0, BH)
    w = pid_w * BW + tl.arange(0, BW)
    hw_off = h[:, None] * W + w[None, :]

    ss = tl.load(S + c * 2 + 0)
    ss2 = tl.load(S + c * 2 + 1)
    mean = ss / count
    var = ss2 / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    g = tl.load(G + c)
    bb = tl.load(Bb + c)

    for d in tl.range(D):
        d_src = (d - s2) % D
        sbase = b_src * bbase + c_src * cbase_b + d_src * dbase + hw_off
        v = tl.load(X + sbase)
        y = (v - mean) * rstd * g + bb
        obase = b * bbase + c * cbase_b + d * dbase + hw_off
        tl.store(Y + obase, y)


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

        BH, BW = 16, 16
        gHW = (triton.cdiv(H, BH), triton.cdiv(W, BW))
        grid = (Bz * C,) + gHW
        _stats_kernel[grid](
            x, S, Bz, C, D, H, W, s0, s1, s2,
            BH=BH, BW=BW,
        )
        _norm_kernel[grid](
            x, y, g, b, S, Bz, C, D, H, W, s0, s1, s2, eps, count,
            BH=BH, BW=BW,
        )
        return y
