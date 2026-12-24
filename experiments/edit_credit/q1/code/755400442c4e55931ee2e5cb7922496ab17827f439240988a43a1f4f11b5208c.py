import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(
    x_ptr, out_ptr,
    C, H, W, kH, kW,
    L, Wout, Hout,
    nCB,            # n * C * kH * kW
    stride, dilation, padding,
    WBLK: tl.constexpr,
):
    b = tl.program_id(0)
    kw = b % kW
    kh = (b // kW) % kH
    c = (b // (kW * kH)) % C
    n = b // (C * kW * kH)

    src_r_base = kh * dilation - padding
    src_c_base = kw * dilation - padding
    xbase = (((n * C + c) * H) * W).to(tl.int64)
    obase = (b * L).to(tl.int64)

    for l0 in tl.range(0, L, WBLK):
        offs = tl.arange(0, WBLK)
        l = l0 + offs
        lm = l < L
        ho = l // Wout
        wo = l % Wout
        src_r = ho * stride + src_r_base
        src_c = wo * stride + src_c_base
        vmask = lm & (src_r >= 0) & (src_r < H) & (src_c >= 0) & (src_c < W)
        val = tl.load(x_ptr + xbase + src_r * W + src_c, mask=vmask, other=0.0)
        val = tl.maximum(val, 0.0)
        tl.store(out_ptr + obase + l, val, mask=lm)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        n, c, h, w = x.shape
        k = self.kernel_size
        if isinstance(k, (tuple, list)):
            kh, kw = k
        else:
            kh = kw = k
        dil = self.dilation
        if isinstance(dil, (tuple, list)):
            dh, dw = dil
        else:
            dh = dw = dil
        pad = self.padding
        if isinstance(pad, (tuple, list)):
            ph, pw = pad
        else:
            ph = pw = pad
        st = self.stride
        if isinstance(st, (tuple, list)):
            sh, sw = st
        else:
            sh = sw = st

        dout_h = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        dout_w = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        lsize = dout_h * dout_w
        x32 = x.contiguous()
        out = torch.empty((n, c * kh * kw, lsize), dtype=x.dtype, device=x.device)
        nCB = n * c * kh * kw
        WBLK = 64
        grid = (nCB,)
        _relu_unfold_kernel[grid](
            x32, out,
            c, h, w, kh, kw,
            lsize, dout_w, dout_h,
            nCB,
            sh, dh, ph,
            WBLK=WBLK,
        )
        return out
