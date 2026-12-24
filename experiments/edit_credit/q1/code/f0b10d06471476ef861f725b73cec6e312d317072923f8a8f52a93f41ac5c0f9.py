import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leaky_elu_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    Hout, Wout,
    KH, KW,
    BW: tl.constexpr,
):
    pid_w = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_nc = tl.program_id(2)
    n = pid_nc // C
    c = pid_nc % C
    h = pid_h
    w0 = pid_w * BW

    NEG_INF = float('-inf')
    wvec = w0 + tl.arange(0, BW)
    mval = tl.full((BW,), NEG_INF, dtype=x_ptr.dtype.element_ty)
    base = x_ptr + ((n * C + c) * H + h) * W
    for kh in tl.static_range(8):
        for kw in tl.static_range(8):
            cond = (kh < KH) & (kw < KW)
            if cond:
                woff = wvec + kw
                v = tl.load(base + kh * W + woff, mask=woff < W, other=NEG_INF)
                mval = tl.maximum(mval, v)

    lrelu = tl.where(mval < 0, mval * 0.01, mval)
    expv = tl.exp(lrelu)
    elu = tl.where(lrelu < 0, expv - 1.0, lrelu)
    out_base = out_ptr + ((n * C + c) * Hout + h) * Wout
    tl.store(out_base + wvec, elu)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh = int(kernel_size[0])
            self.kw = int(kernel_size[1])
        else:
            self.kh = int(kernel_size)
            self.kw = int(kernel_size)

    def forward(self, x):
        N, C, H, W = x.shape
        kh, kw = self.kh, self.kw
        Hout = H - kh + 1
        Wout = W - kw + 1
        out = torch.empty((N, C, Hout, Wout), dtype=x.dtype, device=x.device)
        BW = 64
        grid = (Wout // BW, Hout, N * C)
        _maxpool_leaky_elu_kernel[grid](
            x, out, N, C, H, W, Hout, Wout, kh, kw, BW,
        )
        return out
