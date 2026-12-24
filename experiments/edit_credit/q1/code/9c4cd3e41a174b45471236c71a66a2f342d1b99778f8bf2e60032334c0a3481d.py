import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leaky_elu_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    Hout, Wout,
    pad_h, pad_w,
    KH: tl.constexpr, KW: tl.constexpr,
    BH: tl.constexpr, BW: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_nc = tl.program_id(2)
    n = pid_nc // C
    c = pid_nc % C
    hb = pid_h * BH
    wb = pid_w * BW

    hi = hb + tl.arange(0, BH)
    wi = wb + tl.arange(0, BW)
    hi_ok = hi < Hout
    wi_ok = wi < Wout
    ok = hi_ok[:, None] & wi_ok[None, :]

    # input spatial coords of the receptive-field top-left for each output tile
    si = hi[:, None] - pad_h
    sj = wi[None, :] - pad_w

    base = x_ptr + ((n * C + c) * H) * W  # x[n, c, 0, 0]
    mval = tl.full((BH, BW), float('-inf'), dtype=x_ptr.dtype.element_ty)
    for kh in tl.static_range(KH):
        for kw in tl.static_range(KW):
            row = si + kh
            col = sj + kw
            # single rank-2 mask; no extra rank-1 broadcast is ever formed.
            m = ok & (row >= 0) & (row < H) & (col >= 0) & (col < W)
            v = tl.load(base + row * W + col, mask=m, other=float('-inf'))
            mval = tl.maximum(mval, v)

    lrelu = tl.where(mval < 0, mval * 0.01, mval)
    expv = tl.exp(lrelu)
    elu = tl.where(lrelu < 0, expv - 1.0, lrelu)

    obase = out_ptr + ((n * C + c) * Hout) * Wout
    tl.store(obase + hi[:, None] * Wout + wi[None, :], elu, mask=ok)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.maxpool2d = nn.MaxPool2d(kernel_size)
        self.leakyrelu = nn.LeakyReLU()

    def forward(self, x):
        N, C, H, W = x.shape
        kh, kw = self.maxpool2d.kernel_size
        s0, s1 = self.maxpool2d.stride
        # normalize padding exactly as MaxPool2d does
        if isinstance(self.maxpool2d.padding, int):
            pad_h = pad_w = self.maxpool2d.padding
        else:
            pad_h, pad_w = self.maxpool2d.padding
        # mirror the reference shape contract exactly
        Hout = (H + 2 * pad_h - kh) // s0 + 1
        Wout = (W + 2 * pad_w - kw) // s1 + 1
        out = torch.empty((N, C, Hout, Wout), dtype=x.dtype, device=x.device)
        BH, BW = 16, 16
        grid = ((Hout + BH - 1) // BH, (Wout + BW - 1) // BW, N * C)
        _maxpool_leaky_elu_kernel[grid](
            x, out, N, C, H, W, Hout, Wout, pad_h, pad_w, kh, kw, BH, BW,
        )
        return out
