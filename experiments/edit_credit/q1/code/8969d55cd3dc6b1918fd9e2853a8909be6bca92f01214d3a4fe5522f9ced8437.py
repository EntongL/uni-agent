import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _padflip_2d(X, OUT,
                B, C, H, W, HP, WP,
                PB, PC, PH, PW,
                BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    ti = tl.program_id(2)
    tj = tl.program_id(3)
    ri = tl.arange(0, BLOCK_I)[:, None]
    rj = tl.arange(0, BLOCK_J)[None, :]
    oi = ti * BLOCK_I + ri
    oj = tj * BLOCK_J + rj
    rb = B - 1 - b
    rc = C - 1 - c
    pi = (HP - 1) - oi
    pj = (WP - 1) - oj
    sx = pi - PB
    sy = pj - PW
    valid = (sx >= 0) & (sx < H) & (sy >= 0) & (sy < W)
    src = rb * (C * H * W) + rc * (H * W)
    val = tl.load(X + src + sx * W + sy, mask=valid, other=0.0)
    obase = b * (C * HP * WP) + c * (HP * WP)
    tl.store(OUT + obase + oi * WP + oj, val, mask=(oi < HP) & (oj < WP))


@triton.jit
def _probe1_1d(X, OUT, B, C, H, W, HP, WP, PB, PC, PH, PW, NTI, NTJ,
               BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (C * NTI * NTJ)
    rem = pid - b * (C * NTI * NTJ)
    c = rem // (NTI * NTJ)
    rem = rem - c * (NTI * NTJ)
    ti = rem // NTJ
    tj = rem - ti * NTJ
    ri = tl.arange(0, BLOCK_I)[:, None]
    rj = tl.arange(0, BLOCK_J)[None, :]
    oi = ti * BLOCK_I + ri
    oj = tj * BLOCK_J + rj
    rb = B - 1 - b
    rc = C - 1 - c
    pi = (HP - 1) - oi
    pj = (WP - 1) - oj
    sx = pi - PB
    sy = pj - PW
    valid = (sx >= 0) & (sx < H) & (sy >= 0) & (sy < W)
    src = rb * (C * H * W) + rc * (H * W)
    val = tl.load(X + src + sx * W + sy, mask=valid, other=0.0)
    obase = b * (C * HP * WP) + c * (HP * WP)
    tl.store(OUT + obase + oi * WP + oj, val, mask=(oi < HP) & (oj < WP))


@triton.jit
def _probe2_1d(X, OUT, B, C, H, W, HP, WP, PB, PC, PH, PW, NTI, NTJ,
               BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (C * NTI * NTJ)
    rem = pid - b * (C * NTI * NTJ)
    c = rem // (NTI * NTJ)
    rem = rem - c * (NTI * NTJ)
    ti = rem % NTI
    tj = rem // NTI
    ri = tl.arange(0, BLOCK_I)[:, None]
    rj = tl.arange(0, BLOCK_J)[None, :]
    oi = ti * BLOCK_I + ri
    oj = tj * BLOCK_J + rj
    rb = B - 1 - b
    rc = C - 1 - c
    pi = (HP - 1) - oi
    pj = (WP - 1) - oj
    sx = pi - PB
    sy = pj - PW
    valid = (sx >= 0) & (sx < H) & (sy >= 0) & (sy < W)
    src = rb * (C * H * W) + rc * (H * W)
    val = tl.load(X + src + sx * W + sy, mask=valid, other=0.0)
    obase = b * (C * HP * WP) + c * (HP * WP)
    tl.store(OUT + obase + oi * WP + oj, val, mask=(oi < HP) & (oj < WP))


def _common(x, BI, BJ):
    B, C, H, W = x.shape
    PB = PC = PT = PL = 2
    HP = H + PT + PB
    WP = W + PL + PC
    return x, B, C, H, W, HP, WP, PB, PC, PT, PL, BI, BJ


def _run2d(x):
    x, B, C, H, W, HP, WP, PB, PC, PT, PL, BI, BJ = _common(x, 16, 64)
    out = torch.empty((B, C, HP, WP), device=x.device, dtype=x.dtype)
    _padflip_2d[(B, C, triton.cdiv(HP, 16), triton.cdiv(WP, 64))](
        x, out, B, C, H, W, HP, WP, PB, PC, PT, PL, BLOCK_I=16, BLOCK_J=64)
    return out


def _run1d(x):
    x, B, C, H, W, HP, WP, PB, PC, PT, PL, BI, BJ = _common(x, 16, 64)
    out = torch.empty((B, C, HP, WP), device=x.device, dtype=x.dtype)
    NTI = triton.cdiv(HP, 16)
    NTJ = triton.cdiv(WP, 64)
    _probe1_1d[(B * C * NTI * NTJ,)](
        x, out, B, C, H, W, HP, WP, PB, PC, PT, PL, NTI, NTJ, BLOCK_I=16, BLOCK_J=64)
    return out


def _run1d_alt(x):
    x, B, C, H, W, HP, WP, PB, PC, PT, PL, BI, BJ = _common(x, 16, 64)
    out = torch.empty((B, C, HP, WP), device=x.device, dtype=x.dtype)
    NTI = triton.cdiv(HP, 16)
    NTJ = triton.cdiv(WP, 64)
    _probe2_1d[(B * C * NTI * NTJ,)](
        x, out, B, C, H, W, HP, WP, PB, PC, PT, PL, NTI, NTJ, BLOCK_I=16, BLOCK_J=64)
    return out


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = _run2d(x)
        b1 = _run1d(x)
        b2 = _run1d_alt(x)
        return [a, b1, b2]
