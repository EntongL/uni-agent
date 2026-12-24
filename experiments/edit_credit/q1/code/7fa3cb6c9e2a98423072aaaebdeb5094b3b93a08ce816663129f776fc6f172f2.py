import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_sigmoid_min_kernel(
    x_ptr, w_ptr, cb_ptr, bias_ptr, out_ptr,
    N, C, H, W, OH, OW, OC, KH, KW, Hs, Ws, pad,
    ROW: tl.constexpr, BOC: tl.constexpr,
):
    # out[n,oh,ow] = sigmoid( min over oc of conv_out[n,oc,oh,ow] + bias1d[oc] )
    # conv_out[n,oc,oh,ow] = sum_{ci,kh,kw} x[n,ci,ih,iw] * w[oc,ci,kh,kw] + cb[oc]
    #   ih = oh*Hs + kh - pad ; iw = ow*Ws + kw - pad
    # One program handles one output column tile [oh*OW+ow, oh*OW+BOC); the loop
    # variable `n` runs per batch sample (scalar) and every address arithmetic
    # uses only scalar operands so loads are uniformly scalar-masked.  All tensor
    # extents (ROW, BOC) are compile-time constants.  `wv`/`cbv`/`bv` depend only
    # on scalar oc/ci/kh/kw so they are scalar loads; only the input `x` load
    # (vector iw) is a masked tensor load; the out store mask covers the tail.
    oh = tl.program_id(1)
    oh0 = oh * Hs - pad
    iw0 = tl.arange(0, BOC) * Ws - pad
    iw_ok = (iw0 >= 0) & (iw0 < W)
    oh_ok = (oh0 >= 0) & (oh0 < H)
    iw0c = iw0.reshape(1, BOC)
    outrow_base = out_ptr + oh * OW + tl.arange(0, BOC)

    for n in tl.range(0, N):
        mrow = tl.full((ROW, BOC), float("inf"), dtype=x_ptr.dtype.element_ty)
        for oc in tl.range(0, OC):
            srow = tl.zeros((ROW, BOC), dtype=x_ptr.dtype.element_ty)
            for ci in tl.range(0, C):
                for kh in tl.range(0, KH):
                    ih = oh0 + kh
                    for kw in tl.range(0, KW):
                        iw = iw0c + kw
                        xm = (iw >= 0) & (iw < W)
                        xb = (n * C + ci) * (H * W) + ih * W + iw
                        xv = tl.load(x_ptr + xb, mask=xm & oh_ok, other=0.0)
                        wv = tl.load(w_ptr + (oc * C + ci) * (KH * KW) + kh * KW + kw)
                        srow += xv * wv
            cbv = tl.load(cb_ptr + oc)
            bv = tl.load(bias_ptr + oc)
            mrow = tl.minimum(mrow, srow + (cbv + bv))
        srow = tl.sigmoid(mrow)
        st_mask = (oh_ok & (tl.arange(0, BOC)[None, :] < OW)) & (iw0c < OW)
        tl.store(outrow_base[None, :] + n * (OH * OW), srow, mask=st_mask)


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
        ROW = 16
        BOC = 32
        ROWB = ((OC + ROW - 1) // ROW) * ROW
        _conv2d_sigmoid_min_kernel[(OW // BOC + (1 if OW % BOC else 0), OH)](
            x, w, cb, bias1d, out,
            N, C, H, W, OH, OW, OC, KH, KW, Hs, Ws, pad,
            ROW=ROWB, BOC=BOC,
        )
        return out
