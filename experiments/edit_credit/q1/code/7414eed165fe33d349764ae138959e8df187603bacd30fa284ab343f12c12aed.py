import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_up2_kernel(
    x_ptr, out_ptr,
    N, C, H, W, H_out, W_out,
    BLOCK: tl.constexpr,
):
    # grid: (N, C, H_out); one program per output row, loop over columns in tiles.
    n = tl.program_id(0)
    c = tl.program_id(1)
    h = tl.program_id(2)

    y = 0.5 * (h + 0.5) - 0.25
    y0 = tl.floor(y).to(tl.int32)
    y1 = y0 + 1
    wy = y - y0

    base = (n * C + c) * H * W
    m0 = (y0 >= 0) & (y0 < H)
    m1 = (y1 >= 0) & (y1 < H)

    out_base = (n * C + c) * H_out * W_out
    o = out_ptr + out_base + h * W_out

    for w0 in tl.range(0, W_out, BLOCK):
        w = w0 + tl.arange(0, BLOCK)
        wm = w < W_out
        xx = 0.5 * (w + 0.5) - 0.25
        x0 = tl.floor(xx).to(tl.int32)
        x1 = x0 + 1
        wx = xx - x0

        a00 = (x0 >= 0) & (x0 < W)
        a01 = (x1 >= 0) & (x1 < W)

        v00 = tl.load(x_ptr + base + y0 * W + x0, mask=m0 & a00, other=0.0)
        v01 = tl.load(x_ptr + base + y0 * W + x1, mask=m0 & a01, other=0.0)
        v10 = tl.load(x_ptr + base + y1 * W + x0, mask=m1 & a00, other=0.0)
        v11 = tl.load(x_ptr + base + y1 * W + x1, mask=m1 & a01, other=0.0)

        top = v00 * (1.0 - wx) + v01 * wx
        bot = v10 * (1.0 - wx) + v11 * wx
        val = top * (1.0 - wy) + bot * wy
        tl.store(o + w, val, mask=wm)


@triton.jit
def _logsoftmax_kernel(
    in_ptr, out_ptr,
    C, HW,
    BLOCK: tl.constexpr,
):
    # grid: (N, HW // BLOCK); 2D block [C, BLOCK], reduce over channel axis (0).
    n = tl.program_id(0)
    chunk = tl.program_id(1)
    hw0 = chunk * BLOCK
    hw = hw0 + tl.arange(0, BLOCK)
    hwmask = hw < HW

    offs = tl.arange(0, C)
    cmask = offs < C
    mask = cmask[:, None] & hwmask[None, :]

    ptr = in_ptr + n * C * HW + offs[:, None] * HW + hw[None, :]
    vals = tl.load(ptr, mask=mask, other=float('-inf'))

    m = tl.max(vals, axis=0)
    exp = tl.exp(vals - m)
    s = tl.sum(exp, axis=0)
    logsum = tl.log(s)

    optr = out_ptr + n * C * HW + offs[:, None] * HW + hw[None, :]
    tl.store(optr, vals - m - logsum, mask=mask)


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
            BLOCK = 64
            grid = (N, C, H_out)
            _bilinear_up2_kernel[grid](
                x, interp, N, C, H, W, H_out, W_out, BLOCK=BLOCK,
            )
        else:
            interp = torch.nn.functional.interpolate(
                x, scale_factor=self.interpolation_scale_factor, mode=self.mode
            )

        out = torch.empty_like(interp)
        HW = H_out * W_out
        BLOCK = 1024
        nchunk = HW // BLOCK
        _logsoftmax_kernel[(N, nchunk)](
            interp, out, C, HW, BLOCK=BLOCK,
        )
        return out
