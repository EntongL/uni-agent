import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_conv2d_sigmoid_min_kernel(
    x_ptr, w_ptr, cb_ptr, bias_ptr, out_ptr,
    C, H, W, OH, OW, OC, KH, KW, Hs, Ws, pad,
    BOW: tl.constexpr, BOC: tl.constexpr,
):
    # out[n,oh,ow] = sigmoid( min over oc of conv_out[n,oc,oh,ow] + cb[oc] + bias[oc] ).
    # One program = one (n,oh) slab; vector w/x loads fully masked (no OOB); oc min
    # vectorized with a per-element OC-mask (uniform per element, cancels in min).
    n = tl.program_id(0)
    oh = tl.program_id(1)
    ow_base = tl.arange(0, BOW)
    oc = tl.arange(0, BOC)
    oh0 = oh * Hs - pad
    iw0 = ow_base * Ws - pad
    iwv = iw0 + pad + 0
    iwv = ow_base * Ws - pad
    ih_ok = (oh0 >= 0) & (oh0 < H)
    iw_ok = (iwv >= 0) & (iwv < W)
    iwv_ok = ih_ok & iw_ok
    acc = tl.zeros((BOC, BOW), dtype=x_ptr.dtype.element_ty)
    for ci in tl.range(0, C):
        for kh in tl.range(0, KH):
            ih = oh0 + kh
            xrow = (n * C + ci) * (H * W) + ih * W
            for kw in tl.range(0, KW):
                xv = tl.load(x_ptr + xrow + iwv + kw, mask=iwv_ok, other=0.0)
                wv = tl.load(w_ptr + (oc[:, None] * C + ci) * (KH * KW) + kh * KW + kw,
                             mask=(oc[:, None] < OC), other=0.0)
                acc += wv * xv[None, :]
    cbv = tl.load(cb_ptr + oc, mask=(oc < OC), other=0.0)
    bv = tl.load(bias_ptr + oc, mask=(oc < OC), other=0.0)
    acc += (cbv + bv)[:, None]
    occ = (oc < OC) & iwv_ok
    acc = tl.where(occ[None, :], acc, float("inf"))
    m = tl.min(acc, axis=0)
    s = tl.sigmoid(m)
    tl.store(out_ptr + n * (OH * OW) + oh * OW + ow_base, s)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        OC = self.out_channels
        KH = KW = self.kernel_size
        Hs = Ws = self.stride
        pad = self.padding
        OH = (H + 2 * pad - KH) // Hs + 1
        OW = (W + 2 * pad - KW) // Ws + 1
        dt = x.dtype
        w = self.conv.weight.detach().contiguous().to(dt)
        cb = self.conv.bias.detach().contiguous().to(dt)
        bias1d = self.bias.detach().reshape(-1).contiguous().to(dt)
        out = torch.empty((N, OH, OW), device=x.device, dtype=dt)
        BOW = OW
        BOC = max(16, triton.next_power_of_2(OC))
        _fused_conv2d_sigmoid_min_kernel[(N, OH)](
            x, w, cb, bias1d, out,
            C, H, W, OH, OW, OC, KH, KW, Hs, Ws, pad,
            BOW=BOW, BOC=BOC,
        )
        return out
