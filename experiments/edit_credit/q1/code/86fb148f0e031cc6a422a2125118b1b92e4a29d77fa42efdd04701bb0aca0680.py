import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    X, OUT,
    sB, sC, sL,
    oB, oC, oL,
    KS, STRIDE, PAD, DIL,
    BL: tl.constexpr,
    BK: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    l = tl.program_id(2)

    xb = b * sB + c * sC
    ob = b * oB + c * oC + l * oL

    lo = l * STRIDE - PAD
    hi = lo + KS * DIL

    o = tl.arange(0, BL)
    k = tl.arange(0, BK)

    # window offset relative to the (possibly negative) receptive-field start lo
    w = (o - lo) + k[None, :] * DIL
    inwin = (w >= 0) & (w < KS * DIL) & (k[None, :] < KS)
    p = o + k[None, :] * DIL
    valid = inwin & (p >= 0) & (p < sL)
    pos = tl.where(valid, p, 0)
    # X + xb + pos: xb is a python int scalar, pos is a [BL,BK] tensor -> ok
    val = tl.sqrt(tl.load(X + xb + pos))
    val = tl.where(valid, val, 0.0)
    tl.store(OUT + ob, tl.max(val, axis=0))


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
        eff = DIL * (KS - 1) + 1
        BL = triton.next_power_of_2(eff)
        BK = triton.next_power_of_2(KS)
        # strides in elements (1D contiguous assumed)
        sB, sC, sL = x.stride()
        oB, oC, oL = out.stride()
        grid = (B, C, OL)
        _sqrt_maxpool1d_kernel[grid](
            x, out,
            sB, sC, sL,
            oB, oC, oL,
            KS, self.stride, self.padding, DIL,
            BL=BL, BK=BK,
        )
        return out
