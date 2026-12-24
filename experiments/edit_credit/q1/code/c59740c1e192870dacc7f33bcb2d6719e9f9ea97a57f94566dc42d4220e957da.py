import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zpad_ln_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                    B, C, H, W, OH, OW,
                    PTL, PTT, PBR, PBB,
                    eps,
                    BC: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
                    NH: tl.constexpr, NW: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (OH * OW)
    rem = pid % (OH * OW)
    h = rem // OW
    w = rem % OW

    chs = tl.arange(0, BC)
    hi = tl.arange(0, BH)
    wj = tl.arange(0, BW)
    HW = H * W
    wv = tl.load(w_ptr + chs)
    bv = tl.load(b_ptr + chs)

    # pass 1: accumulate sum and sum-of-squares over the whole HW region
    sumv = tl.zeros((BC,), dtype=x_ptr.dtype.element_ty)
    sqv = tl.zeros((BC,), dtype=x_ptr.dtype.element_ty)
    for t in range(NH * NW):
        th = t // NW
        tw = t - th * NW
        i = th * BH + hi
        j = tw * BW + wj
        inHW = (i < H) & (j < W)
        src = (b * C * H * W + chs[:, None, None] * HW
               + i[None, :, None] * W + j[None, None, :])
        m = (chs[:, None, None] < C) & inHW[None, :, None]
        xv = tl.load(x_ptr + src, mask=m, other=0.0)
        sumv += tl.sum(xv, 1)
        sqv += tl.sum(xv * xv, 1)

    mean = sumv / HW
    var = sqv / HW - mean * mean
    rstd = tl.rsqrt(var + eps)
    outw = wv * rstd
    outb = bv - mean * outw

    # pass 2: normalize each HW tile and scatter into the padded output region
    for t in range(NH * NW):
        th = t // NW
        tw = t - th * NW
        i = th * BH + hi
        j = tw * BW + wj
        inHW = (i < H) & (j < W)
        src = (b * C * H * W + chs[:, None, None] * HW
               + i[None, :, None] * W + j[None, None, :])
        m = (chs[:, None, None] < C) & inHW[None, :, None]
        xv = tl.load(x_ptr + src, mask=m, other=0.0)
        outv = xv * outw[:, None, None] + outb[:, None, None]
        oidx = (b * C * OH * OW + chs[:, None, None] * (OH * OW)
                + (i + PTT)[None, :, None] * OW + (j + PTL)[None, None, :])
        omask = (chs[:, None, None] < C) & inHW[None, :, None]
        tl.store(out_ptr + oidx, outv, mask=omask)


def _launch(x, weight, bias, eps, C, H, W, pad, BH, BW):
    ptl, ptr, ptt, pbb = pad
    OH = H + ptt + pbb
    OW = W + ptl + ptr
    B = x.shape[0]
    BC = triton.next_power_of_2(max(1, C))
    out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)
    if ptt or pbb or ptl or ptr:
        out.zero_()
    NH = (H + BH - 1) // BH
    NW = (W + BW - 1) // BW
    grid = (B * OH * OW,)
    _zpad_ln_kernel[grid](x, weight, bias, out,
                          B, C, H, W, OH, OW,
                          ptl, ptt, ptr, pbb,
                          eps,
                          BC=BC, BH=BH, BW=BW, NH=NH, NW=NW)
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
        cap = 256
        BW = min(triton.next_power_of_2(max(1, W)), cap)
        BH = min(triton.next_power_of_2(max(1, H)), max(1, cap // BW))
        return _launch(x, self.weight, self.bias, self.eps, C, H, W, self.pad, BH, BW)
