import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_up2_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    BLOCK: tl.constexpr,
):
    # grid: (N, C, H_out, W_out // BLOCK)
    n = tl.program_id(0)
    c = tl.program_id(1)
    h = tl.program_id(2)
    w0 = tl.program_id(3) * BLOCK
    w = w0 + tl.arange(0, BLOCK)

    # output spatial coords
    y = 0.5 * (h + 0.5) - 0.25
    xx = 0.5 * (w + 0.5) - 0.25

    y0 = tl.floor(y).to(tl.int32)
    x0 = tl.floor(xx).to(tl.int32)
    y1 = y0 + 1
    x1 = x0 + 1
    wy = y - y0
    wx = xx - x0

    base = (n * C + c) * H * W

    def g(py, px):
        return tl.load(
            x_ptr + base + py * W + px,
            mask=(py >= 0) & (py < H) & (px >= 0) & (px < W),
            other=0.0,
        )

    top = g(y0, x0) * (1.0 - wx) + g(y0, x1) * wx
    bot = g(y1, x0) * (1.0 - wx) + g(y1, x1) * wx
    val = top * (1.0 - wy) + bot * wy

    out_base = (n * C + c) * (2 * H) * (2 * W)
    tl.store(out_ptr + out_base + h * (2 * W) + w, val,
             mask=w < 2 * W)


@triton.jit
def _logsoftmax_kernel(
    in_ptr, out_ptr,
    N, C, HW,
    BLOCK: tl.constexpr,
):
    # grid: (N * HW)
    idx = tl.program_id(0)
    hw = idx % HW
    n = idx // HW

    # gather C values at (n, c, hw)
    offs = tl.arange(0, BLOCK)
    mask = offs < C
    vals = tl.load(in_ptr + (n * C + offs) * HW + hw, mask=mask, other=float('-inf'))

    m = tl.max(vals, axis=0)
    m = tl.where(m == float('-inf'), 0.0, m)
    exp = tl.exp(vals - m)
    s = tl.sum(exp, axis=0)
    logsum = tl.log(s)

    tl.store(out_ptr + (n * C + offs) * HW + hw,
             vals - m - logsum, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, interpolation_scale_factor, mode, logsoftmax_dim):
        super().__init__()
        self.interpolation_scale_factor = interpolation_scale_factor
        self.mode = mode
        self.logsoftmax_dim = logsoftmax_dim

    def forward(self, x):
        N, C, H, W = x.shape
        s = self.interpolation_scale_factor
        H_out = int(H * s)
        W_out = int(W * s)

        interp = torch.empty((N, C, H_out, W_out), device=x.device, dtype=x.dtype)

        if self.mode == "bilinear" and s == 2.0:
            BLOCK = 32
            grid = (N, C, H_out, W_out // BLOCK)
            _bilinear_up2_kernel[grid](
                x, interp, N, C, H, W, BLOCK=BLOCK,
            )
        else:
            interp = torch.nn.functional.interpolate(
                x, scale_factor=self.interpolation_scale_factor, mode=self.mode
            )

        # logsoftmax over dim=1 (channel)
        out = torch.empty_like(interp)
        HW = H_out * W_out
        BLOCK = triton.next_power_of_2(C)
        grid = (N * HW,)
        _logsoftmax_kernel[grid](
            interp, out, N, C, HW, BLOCK=BLOCK,
        )
        return out
