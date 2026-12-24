import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(
    x_ptr, out_ptr,
    C, H, W, kH, kW,
    L, Wout, Hout,
    nC,          # C * kH * kW
    nKC,         # kH * kW
    rows,        # total rows = N * nC * L
    stride, dilation, padding,
    BLOCK: tl.constexpr,
):
    pid0 = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    r0 = pid0 * BLOCK
    for i in tl.range(0, rows, BLOCK):
        r = r0 + i + offs
        rm = r < rows
        rr = tl.where(rm, r, 0)
        l = rr % L
        krow = rr // L
        kw = krow % nKC
        kh = (krow // nKC) % kH
        c = krow // (nKC * kH)
        n = krow // (nC * kH)  # n = rr // (nC * L)
        # careful: krow = rr // L ; n = rr // (nC * L)
        n = rr // (nC * L)
        ho = l // Wout
        wo = l % Wout
        src_r = ho * stride + kh * dilation - padding
        src_c = wo * stride + kw * dilation - padding
        vmask = rm & (src_r >= 0) & (src_r < H) & (src_c >= 0) & (src_c < W)
        xoff = (((n * C + c) * H + src_r) * W + src_c).to(tl.int64)
        val = tl.load(x_ptr + xoff, mask=vmask, other=0.0)
        val = tl.maximum(val, 0.0)
        tl.store(out_ptr + rr.to(tl.int64), val, mask=rm)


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
        rows = n * c * kh * kw * lsize
        nKC = kh * kw
        nC = c * kh * kw
        BLOCK = 256
        g0 = (rows + BLOCK - 1) // BLOCK
        grid = (g0,)
        _relu_unfold_kernel[grid](
            x32, out,
            c, h, w, kh, kw,
            lsize, dout_w, dout_h,
            nC, nKC, rows,
            sh, dh, ph,
            BLOCK=BLOCK,
        )
        return out
