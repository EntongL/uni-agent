import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(
    x_ptr, out_ptr,
    C, H, W, kH, kW,
    Wout, Hout,
    stride, dilation, padding,
    WBLK: tl.constexpr,
):
    pid0 = tl.program_id(0)   # n * Hout + ho
    c = tl.program_id(1)
    kk = tl.program_id(2)
    n = pid0 // Hout
    ho = pid0 % Hout
    kh = kk // kW
    kw = kk % kW
    k = c * (kH * kW) + kh * kW + kw

    src_r = ho * stride + kh * dilation - padding
    r_in = (src_r >= 0) & (src_r < H)
    # base pointer for this (n, c, src_r); column varies by wo and kw
    base = (((n * C + c) * H + src_r) * W).to(tl.int64)
    for wo0 in tl.range(0, Wout, WBLK):
        offs = tl.arange(0, WBLK)
        wo = wo0 + offs
        wmask = wo < Wout
        src_c = wo * stride + kw * dilation - padding
        vmask = r_in & wmask & (src_c >= 0) & (src_c < W)
        val = tl.load(x_ptr + base + src_c, mask=vmask, other=0.0)
        val = tl.maximum(val, 0.0)
        l = ho * Wout + wo
        ooff = (k * (Hout * Wout) + l).to(tl.int64)
        tl.store(out_ptr + ooff, val, mask=wmask)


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
        x32 = x.contiguous()
        out = torch.empty((n, c * kh * kw, dout_h * dout_w), dtype=x.dtype, device=x.device)
        WBLK = 32
        grid = (n * dout_h, c, kh * kw)
        _relu_unfold_kernel[grid](
            x32, out,
            c, h, w, kh, kw,
            dout_w, dout_h,
            sh, dh, ph,
            WBLK=WBLK,
        )
        return out
