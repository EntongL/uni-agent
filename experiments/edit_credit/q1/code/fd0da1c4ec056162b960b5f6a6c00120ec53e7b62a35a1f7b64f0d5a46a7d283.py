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
    TL: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    lb = tl.program_id(2)

    xb = b * sB + c * sC
    ob = b * oB + c * oC
    l0 = lb * TL

    o = tl.arange(0, BL)

    for li in tl.range(0, TL):
        l = l0 + li
        lo = l * STRIDE - PAD
        hi = lo + EFF  # = lo + KS * DIL
        inwin = (o >= lo) & (o < hi)
        valid = inwin & (o >= 0) & (o < sL)
        pos = tl.where(valid, o, 0)
        # X + xb + pos: xb is a python int scalar, pos is a 1-D [BL] tensor -> ok
        val = tl.sqrt(tl.load(X + xb + pos))
        val = tl.where(valid, val, 0.0)
        tl.store(OUT + ob + l * oL, tl.max(val))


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
        sB, sC, sL = x.stride()
        oB, oC, oL = out.stride()
        # 3-D grid (B, C, NL): each program covers TL consecutive output
        # positions along L via a tl.range loop, keeping the total program
        # count (B*C*NL) small so it stays under the backend coreDim cap.
        TL = 4
        NL = (OL + TL - 1) // TL
        grid = (B, C, NL)
        _sqrt_maxpool1d_kernel[grid](
            x, out,
            sB, sC, sL,
            oB, oC, oL,
            OL,
            KS, self.stride, self.padding, DIL,
            EFF,
            BL=BL, TL=TL,
        )
        return out
