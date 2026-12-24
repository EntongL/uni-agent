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
    LT: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)

    xb = b * sB + c * sC
    ob = b * oB + c * oC

    o = tl.arange(0, BL)   # offset within receptive field, in [0, EFF)
    k = tl.arange(0, BK)   # kernel element index, in [0, KS)

    # window offset relative to the (possibly negative) receptive-field start lo
    w = o[:, None] + k[None, :] * DIL

    for l0 in tl.range(0, OL, LT):
        l = l0 + tl.arange(0, LT)
        lo = l * STRIDE - PAD
        hi = lo + EFF  # = lo + KS * DIL

        inwin = (w >= 0) & (w < EFF)          # [LT, BK]
        p = lo[:, None] + o[:, None] + k[None, :] * DIL  # source pos, [LT, BK]
        valid = inwin & (p >= 0) & (p < sL)
        pp = tl.where(valid, p, 0)
        val = tl.sqrt(tl.load(X + xb + pp))
        val = tl.where(valid, val, 0.0)
        mx = tl.max(val, axis=1)              # [LT]
        tl.store(OUT + ob + l * oL, mx)


def _maxpool1d_out_size(L, kernel_size, stride, padding, dilation):
    # ceil mode = False
    effective = dilation * (kernel_size - 1) + 1
    return (L + 2 * padding - effective) // stride + 1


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
        # one program per (b, c) covering the whole output length in tiles of LT;
        # grid (B, C) keeps coreDim = B*C small (<= 65535).
        LT = 16
        grid = (B, C)
        _sqrt_maxpool1d_kernel[grid](
            x, out,
            sB, sC, sL,
            oB, oC, oL,
            OL,
            KS, self.stride, self.padding, DIL,
            EFF,
            BL=BL, BK=BK, LT=LT,
        )
        return out
