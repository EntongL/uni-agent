import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zpad_ln_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                    B, C, H, W, OH, OW,
                    PTL, PTT, PBR, PBB,
                    eps,
                    NPROG: tl.constexpr, BLK: tl.constexpr,
                    BC: tl.constexpr, BHW: tl.constexpr):
    p = tl.program_id(0)
    b = tl.program_id(1)
    c = tl.program_id(2)

    hw = H * W
    HW = H * W
    hwow = OH * OW
    bch = b * C * hw
    bco = b * C * hwow

    offs = tl.arange(0, BLK)
    chs = tl.arange(0, BC)

    # pass 1: accumulate LN statistics over the full spatial region (loop over 256 programs)
    s = tl.zeros((BC,), dtype=x_ptr.dtype.element_ty)
    q = tl.zeros((BC,), dtype=x_ptr.dtype.element_ty)
    for t in tl.programs(0):
        base = t * BHW
        msp = base + offs < hw
        mm = msp[None, :] & (chs[:, None] < C)
        xv = tl.load(x_ptr + (bch + chs[:, None] * hw + (base + offs)[None, :]),
                     mask=mm, other=0.0)
        s += tl.sum(xv, 1)
        q += tl.sum(xv * xv, 1)

    mean = s / HW
    # PyTorch LayerNorm uses the unbiased variance estimator
    var = (q / HW - mean * mean) * (HW / (HW - 1))
    rstd = tl.rsqrt(var + eps)
    wv = tl.load(w_ptr + chs, mask=chs < C, other=0.0)
    bv = tl.load(b_ptr + chs, mask=chs < C, other=0.0)
    a = wv * rstd
    bb = bv - mean * a

    # pass 2: normalize each spatial pixel and scatter into the padded output
    for t in tl.programs(0):
        base = t * BHW
        msp = base + offs < hw
        mm = msp[None, :] & (chs[:, None] < C)
        xv = tl.load(x_ptr + (bch + chs[:, None] * hw + (base + offs)[None, :]),
                     mask=mm, other=0.0)
        ov = xv * a[:, None] + bb[:, None]
        r = (base + offs) // W
        cc = (base + offs) % W
        oi = r + PTT
        oj = cc + PTL
        optr = out_ptr + (bco + chs[:, None] * hwow + oi[None, :] * OW + oj[None, :])
        omask = mm & ((oi < OH)[None, :]) & ((oj < OW)[None, :])
        tl.store(optr, ov, mask=omask)

    # zero-fill only the padded border pixels (never a real spatial pixel)
    for t in tl.programs(0):
        base = t * BHW
        r = base + offs
        cc = r % W
        msp = r < hw
        oi = r // W + PTT
        oj = cc + PTL
        iok = (oi < OH) & (oj < OW)
        bmask = (~msp) & iok
        bmm = bmask[None, :] & (chs[:, None] < C)
        optr = out_ptr + (bco + chs[:, None] * hwow + oi[None, :] * OW + oj[None, :])
        tl.store(optr, tl.zeros((BC, BLK), dtype=out_ptr.dtype.element_ty), mask=bmm)


def _launch(x, weight, bias, eps, C, H, W, pad, NPROG, BLK, BHW):
    ptl, ptr, ptt, pbb = pad
    OH = H + ptt + pbb
    OW = W + ptl + ptr
    B = x.shape[0]
    BC = triton.next_power_of_2(C)
    out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)
    grid = (NPROG, B, C)
    _zpad_ln_kernel[grid](x, weight, bias, out,
                          B, C, H, W, OH, OW,
                          ptl, ptt, ptr, pbb,
                          eps,
                          NPROG=NPROG, BLK=BLK, BC=BC, BHW=BHW)
    return out


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.C = int(num_channels)
        self.pad = tuple(int(p) for p in padding)
        self.register_buffer("weight", torch.ones(self.C, dtype=torch.float32))
        self.register_buffer("bias", torch.zeros(self.C, dtype=torch.float32))
        self.eps = 1e-5

    def forward(self, x):
        C = self.C
        H = x.shape[2]
        W = x.shape[3]
        hw = H * W
        NPROG = 256
        BHW = triton.cdiv(hw, NPROG)
        BLK = triton.next_power_of_2(BHW)
        return _launch(x, self.weight, self.bias, self.eps, C, H, W, self.pad, NPROG, BLK, BHW)
