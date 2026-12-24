import torch
import torch.nn as nn
import triton
import triton.language as tl


def _as_list(v):
    if isinstance(v, (tuple, list)):
        return int(v[0]), int(v[1])
    return int(v), int(v)


@triton.jit
def _fused_ct_conv_bias_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    B, C, H, W, OC, KH, KW, OH, OW, SH, SW, PH, PW, OPH, OPW,
):
    # one program: one (batch, oc, hi, wi) pixel over a [32,32] output tile
    hidx = tl.program_id(0) * 32 + tl.arange(0, 32)[:, None]
    widx = tl.program_id(1) * 32 + tl.arange(0, 32)[None, :]
    b = tl.program_id(2)
    oc = tl.program_id(3)
    valid = (hidx < OH) & (widx < OW)
    hh = tl.where(valid, hidx, 0)
    ww = tl.where(valid, widx, 0)
    hh2 = hh[:, None]
    ww2 = ww[:, None]
    # output -> input transpose index: yi = floor((ho+PH)/SH)
    yi = (hh2 + PH) // SH
    xi = (ww2 + PW) // SW
    yin = tl.where((yi >= 0) & (yi < H), yi, 0)
    xin = tl.where((xi >= 0) & (xi < W), xi, 0)
    base = b * C * H * W + yin * W + xin
    acc = tl.zeros((32, 32), dtype=tl.float32)
    for ic in tl.static_range(C):
        icb = base + ic * H * W
        for ki in tl.static_range(KH):
            ysrc = (hh2 + ki) - yi * SH - ki
            for kj in tl.static_range(KW):
                xsrc = (ww2 + kj) - xi * SW - kj
                wmask = (ki < KH) & (kj < KW) & (hidx == (yi * SH + ki)) & (widx == (xi * SW + kj))
                wv = tl.load(w_ptr + ((oc * C + ic) * KH + ki) * KW + kj, mask=wmask, other=0.0)
                m = wmask & valid
                xv = tl.load(x_ptr + icb + ysrc * W + xsrc, mask=m, other=0.0)
                acc += xv * wv
    bv = tl.load(bias_ptr + oc)
    acc = acc + bv
    outoff = ((b * OC + oc) * OH + hidx) * OW + widx
    tl.store(out_ptr + outoff, acc, mask=valid)


@triton.jit
def _channel_cumsum_kernel(
    in_ptr, out_ptr, B, OC, OH, OW,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)
    hi = tl.program_id(2)
    wi0 = tl.program_id(3) * 32
    widx = wi0 + tl.arange(0, 32)
    m = widx < OW
    widxc = tl.where(m, widx, 0)
    base = (b * OC + oc) * OH * OW + hi * OW
    ptr = in_ptr + base + widxc
    v = tl.load(ptr, mask=m, other=0.0)
    cs = tl.cumsum(v, 0)
    tl.store(out_ptr + base + widxc, cs, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = _as_list(kernel_size)
        self.stride = _as_list(stride)
        self.padding = _as_list(padding)
        self.output_padding = _as_list(output_padding)
        self.bsize = int(bias_shape[0])
        self.register_buffer("weight", torch.empty(self.out_channels, self.in_channels, *self.kernel_size, dtype=torch.float32))
        self.register_buffer("bias", torch.empty(self.out_channels, dtype=torch.float32))

    def _forward(self, x):
        dev = x.device
        dtype = x.dtype
        x = x.contiguous().to(dtype)
        B, C, H, W = int(x.shape[0]), int(x.shape[1]), int(x.shape[2]), int(x.shape[3])
        OC = self.out_channels
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        oph, opw = self.output_padding
        OH = (H - 1) * sh - 2 * ph + kh + oph
        OW = (W - 1) * sw - 2 * pw + kw + opw
        wbuf = self.weight.to(device=dev, dtype=dtype).reshape(OC, C, kh, kw).contiguous()
        bbuf = self.bias.to(device=dev, dtype=dtype).reshape(OC).contiguous()
        tmp = torch.empty((B, OC, OH, OW), device=dev, dtype=dtype)
        _fused_ct_conv_bias_kernel[(OH // 32, OW // 32, B, OC)](
            x, wbuf, bbuf, tmp,
            B, C, H, W, OC, kh, kw, OH, OW, sh, sw, ph, pw, oph, opw,
        )
        out = torch.empty_like(tmp)
        _channel_cumsum_kernel[(B, OC, OH, OW // 32)](
            tmp, out, B, OC, OH, OW,
        )
        return out

    def forward(self, x):
        return self._forward(x)


def get_inputs():
    return [torch.randn(128, 3, 32, 32)]


def get_init_inputs():
    return [3, 16, 3, 2, 1, 1, (16, 1, 1)]
