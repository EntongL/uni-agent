import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_1d_kernel(
    X, OUT,
    N, C, H, W,
    Hout, Wout,
    total,
    CW,        # C * H * W  (elements per n)
    HW,        # H * W       (elements per (n,c))
    CWO,       # C * Hout * Wout (out elements per n)
    HWO,       # Hout * Wout     (out elements per (n,c))
    BLK: tl.constexpr,
):
    base = tl.program_id(0).to(tl.int32) * BLK
    offs = base + tl.arange(0, BLK)
    valid = offs < total

    # decompose flat out index -> (n, c, oi, oj)
    rn = offs // CWO
    r1 = offs % CWO
    c = r1 // HWO
    r2 = r1 % HWO
    oi = r2 // Wout
    oj = r2 % Wout

    ih = 2 * oi
    iw = 2 * oj

    in_plane = rn * CW + c * HW
    o_plane = rn * CWO + c * HWO

    b00 = in_plane + ih * W + iw
    b01 = b00 + 1
    b10 = b00 + W
    b11 = b00 + W + 1

    r00 = tl.load(X + b00, mask=valid, other=0.0)
    r01 = tl.load(X + b01, mask=valid, other=0.0)
    r10 = tl.load(X + b10, mask=valid, other=0.0)
    r11 = tl.load(X + b11, mask=valid, other=0.0)

    val = (
        tl.maximum(r00, 0.0)
        + tl.maximum(r01, 0.0)
        + tl.maximum(r10, 0.0)
        + tl.maximum(r11, 0.0)
    ) * 0.25

    tl.store(OUT + o_plane + oi * Wout + oj, val, mask=valid)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        Hout = H // 2
        Wout = W // 2

        out = torch.empty((N, C, Hout, Wout), device=x.device, dtype=x.dtype)

        total = N * C * Hout * Wout
        if total == 0:
            return out

        BLK = 128
        nprog = (total + BLK - 1) // BLK

        _relu_avgpool2d_1d_kernel[(nprog,)](
            x, out,
            N, C, H, W,
            Hout, Wout,
            total,
            C * H * W,
            H * W,
            C * Hout * Wout,
            Hout * Wout,
            BLK=BLK,
        )
        return out
