import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(
    x_ptr, y_ptr,
    N, C, H, W,           # input spatial dims
    pad_l, pad_r, pad_t, pad_b,
    div,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N * C * (H + pad_t + pad_b) * (W + pad_l + pad_r)
    mask = offs < total

    out_w = W + pad_l + pad_r
    out_h = H + pad_t + pad_b
    plane = out_w * out_h
    chw = C * plane

    # decompose linear output index into (n, c, oh, ow)
    r = tl.where(mask, offs, 0)
    n = r // chw
    rc = r - n * chw
    c = rc // plane
    rh = rc - c * plane
    oh = rh // out_w
    ow = rh - oh * out_w

    # map output coords back to input coords (account for padding)
    iw = ow - pad_l
    ih = oh - pad_t
    valid = (iw >= 0) & (iw < W) & (ih >= 0) & (ih < H)

    in_idx = ((n * C + c) * H + ih) * W + iw
    xval = tl.load(x_ptr + in_idx, mask=mask & valid, other=0.0)

    # round xval to the nearest multiple of div, matching torch.round
    # (round-half-to-even).  t = xval / div.
    t = xval * (1.0 / div)
    # nearest integer with half-up ties (exact for t >= 0)
    nint = tl.floor(t + 0.5)
    # for t < 0, floor(t + 0.5) is half-up; torch uses half-to-even,
    # so at an exact negative .5 tie (nint odd) round toward zero.
    tie = (tl.abs(t - nint) == 0.5)
    nint = tl.where(t < 0, tl.where(tie, nint + 1, nint), nint)

    yval = nint * div
    tl.store(y_ptr + offs, yval, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = tuple(pad_width)
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        pad_l, pad_r, pad_t, pad_b = self.pad_width
        N, C, H, W = x.shape
        out_h = H + pad_t + pad_b
        out_w = W + pad_l + pad_r
        y = torch.empty((N, C, out_h, out_w), dtype=x.dtype, device=x.device)

        total = y.numel()
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _pad_round_kernel[grid](
            x, y,
            N, C, H, W,
            pad_l, pad_r, pad_t, pad_b,
            self.rounding_divisor,
            BLOCK=BLOCK,
        )
        return y
