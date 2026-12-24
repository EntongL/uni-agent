import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(
    x_ptr, out_ptr,
    N, C, H, W, kH, kW,
    L, Wout, Hout,
    stride, dilation, padding,
    LBLK: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    pid2 = tl.program_id(2)
    n = pid0 // Hout
    ho = pid0 % Hout
    c = pid1
    kh = pid2 // kW
    kw = pid2 % kW

    offs = tl.arange(0, LBLK)
    lm = offs < L
    wo = offs // Wout
    lc = offs % Wout
    # source row/col in the (padded) feature map for this window + offset
    src_r = ho * stride + kh * dilation - padding
    src_c = lc * stride + kw * dilation - padding
    vmask = lm & (src_r >= 0) & (src_r < H) & (src_c >= 0) & (src_c < W)
    xoff = (((n * C + c) * H + src_r) * W + src_c).to(tl.int64)
    val = tl.load(x_ptr + xoff, mask=vmask, other=0.0)
    val = tl.maximum(val, 0.0)
    # out index: row k = c*kH*kW + kh*kW + kw ; col l = ho*Wout + wo
    k = c * (kH * kW) + kh * kW + kw
    lcol = ho * Wout + wo
    ooff = ((k * L + lcol).to(tl.int64))
    tl.store(out_ptr + ooff, val, mask=lm)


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
        LBLK = triton.next_power_of_2(lsize)
        grid = (n * dout_h, c, kh * kw)
        _relu_unfold_kernel[grid](
            x32, out,
            n, c, h, w, kh, kw,
            lsize, dout_w, dout_h,
            sh, dh, ph,
            LBLK=LBLK,
        )
        return out
