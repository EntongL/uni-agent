import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_triu_kernel(X, Out,
                      K, L,
                      C, N,
                      NSLICE, SL, KBL, LBL,
                      BK: tl.constexpr, BL: tl.constexpr):
    pid_k = tl.program_id(0)
    pid_l = tl.program_id(1)
    base = (pid_k * BK) * L + (pid_l * BL)

    rrow = tl.arange(0, BK)[:, None]
    rcol = tl.arange(0, BL)[None, :]
    kk = pid_k * BK + rrow
    ll = pid_l * BL + rcol
    triu_keep = kk >= ll

    acc = tl.zeros((BK, BL), dtype=tl.float32)

    cstart = tl.where(NSLICE < 0, 0, NSLICE * SL)
    cstop = tl.where(NSLICE < 0, C, (NSLICE + 1) * SL)

    cs = cstart
    while cs < cstop:
        c = cs
        # per-c-scalar trig for this C-slice (broadcast to full 4096-thread block, uniform)
        xc = tl.load(X + c * K * L + base)  # scalar, full KBL*LBL tile for this c
        y = xc + 1e-7
        y2 = y * y
        z2 = y2 - 1.0
        f = 1.0 / tl.sqrt(-z2)
        r = 0.14227294921875
        r = r * z2 + 0.14801025390625
        r = r * z2 + 0.1546630859375
        r = r * z2 + 0.16241455078125
        r = r * z2 + 0.17144775390625
        r = r * z2 + 0.1820068359375
        r = r * z2 + 0.1943359375
        r = r * z2 + 0.208740234375
        r = r * z2 + 0.2255859375
        r = r * z2 + 0.24609375
        r = r * z2 + 0.2734375
        r = r * z2 + 0.3125
        r = r * z2 + 0.375
        r = r * z2 + 0.5
        asin_y = y * f * r
        pos = tl.where(xc > 0.0, 1.0, -1.0)
        asin_x = pos * asin_y
        asin_x = tl.where(xc >= 1.0, 1.57079632679489661923, asin_x)
        asin_x = tl.where(xc <= -1.0, -1.57079632679489661923, asin_x)
        val_c = 1.57079632679489661923 - asin_x

        # this program's (k,l) positions within this c's row-block (identity)
        kloc = tl.arange(0, KBL)[:, None]
        lloc = tl.arange(0, LBL)[None, :]
        offs2 = c * KBL * LBL + (kloc * LBL + lloc)
        acc = tl.where((kk == kloc) & (ll == lloc) & triu_keep, val_c, acc)
        cs += 1

    offs3 = N * KBL * LBL + (rrow * KBL + rcol)
    tl.store(Out + offs3, acc)


def _launch(x):
    C, K, L = x.shape
    out = torch.empty_like(x)
    KBL = 64
    LBL = 64
    BK = KBL // K
    BL = LBL // L
    N = (KBL * LBL) // (K * L)
    SL = max(1, (KBL * LBL) // (N * K * L))
    NSLICE = triton.cdiv(C, SL)
    grid = (K // BK, L // BL)
    _acos_triu_kernel[grid](x, out, K, L, C, N, NSLICE, SL, KBL, LBL, BK=BK, BL=BL)
    return out


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        return _launch(x)
