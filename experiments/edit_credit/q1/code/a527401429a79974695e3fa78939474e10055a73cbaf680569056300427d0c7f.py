import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    X, OUT,
    sB, sC, sL,
    oB, oC, oL,
    OL,
    KS, STRIDE, PAD, DIL,
    EFF,
    BL: tl.constexpr,
    BK: tl.constexpr,
    TL: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    lb = tl.program_id(2)
    l0 = lb * TL

    xb = b * sB + c * sC
    ob = b * oB + c * oC

    o = tl.arange(0, BL)   # receptive-field offset in [0, EFF); BL == EFF for inputs
    k = tl.arange(0, BK)   # kernel element index in [0, KS)

    for li in tl.range(0, TL):
        l = l0 + li
        lo = l * STRIDE - PAD
        hi = lo + EFF  # = lo + KS * DIL
        # in-window positions are exactly [lo, hi); no index clamping, so padded
        # (negative) window slots read masked garbage -> 0 and never enter the max.
        inwin = (o >= lo) & (o < hi)
        p = o + lo + k[None, :] * DIL          # [BL, BK]
        valid = inwin[:, None] & (k[None, :] < KS)
        val = tl.sqrt(tl.load(X + xb + p))
        val = tl.where(valid, val, 0.0)
        tl.store(OUT + ob + l * oL, tl.max(val, axis=0))


def _maxpool1d_out_size(L, kernel_size, stride, padding, dilation):
    # ceil mode = False
    effective = dilation * (kernel_size - 1) + 1
    return (L + 2 * padding - effective) // stride + 1


def _pow2_atleast(v):
    p = 1
    while p < v:
        p <<= 1
    return p


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        B, C, L = x.shape
        S = L
        OL = _maxpool1d_out_size(L, self.kernel_size, self.stride, self.padding, self.dilation)
        out = torch.empty((B, C, OL), dtype=x.dtype, device=x.device)
        KS = self.kernel_size
        DIL = self.dilation
        EFF = DIL * (KS - 1) + 1
        BL = triton.next_power_of_2(EFF)
        BK = triton.next_power_of_2(KS)
        sB, sC, sL = x.stride()
        oB, oC, oL = out.stride()
        # grid (B, C, NL); each program covers TL consecutive output positions via
        # a tl.range loop. NL = OL / TL with TL chosen so the grid is exact and the
        # per-axis dim stays under the backend coreDim cap (<= 65535).
        TL = _pow2_atleast(OL // 65535)
        NL = OL // TL
        grid = (B, C, NL)
        _sqrt_maxpool1d_kernel[grid](
            x, out,
            sB, sC, sL,
            oB, oC, oL,
            OL,
            KS, self.stride, self.padding, DIL,
            EFF,
            BL=BL, BK=BK, TL=TL,
        )
        return out
