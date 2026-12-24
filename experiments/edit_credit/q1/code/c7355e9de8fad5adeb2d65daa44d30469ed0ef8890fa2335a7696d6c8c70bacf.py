import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    X, OUT,
    sB, sC, sL,
    oB, oC, oL,
    OL, C, BC,
    KS, STRIDE, PAD, DIL,
    EFF,
    BL: tl.constexpr,
):
    pids = tl.program_id(0)
    l = pids % OL
    c = (pids // OL) % C
    b = pids // BC

    xb = b * sB + c * sC
    ob = pids * oL

    lo = l * STRIDE - PAD
    hi = lo + EFF  # = lo + KS * DIL

    o = tl.arange(0, BL)
    inwin = (o >= lo) & (o < hi)
    valid = inwin & (o >= 0) & (o < sL)
    pos = tl.where(valid, o, 0)
    # X + xb + pos: xb is a python int scalar, pos is a 1-D [BL] tensor -> ok
    val = tl.sqrt(tl.load(X + xb + pos))
    val = tl.where(valid, val, 0.0)
    tl.store(OUT + ob, tl.max(val))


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
        # flatten (b, c, l) -> pids = b*BC + c*OL + l ; each output element
        # gets exactly one distinct id, so the 1-D program-id space covers all
        # positions without any 2-D coreDim.
        BC = C * OL
        total = B * C * OL
        grid = (total,)
        _sqrt_maxpool1d_kernel[grid](
            x, out,
            sB, sC, sL,
            oB, oC, oL,
            OL, C, BC,
            KS, self.stride, self.padding, DIL,
            EFF,
            BL=BL,
        )
        return out
