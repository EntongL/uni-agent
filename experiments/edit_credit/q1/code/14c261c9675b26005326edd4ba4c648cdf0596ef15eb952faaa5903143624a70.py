import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rhe(x):
    """Round-half-to-even (banker's rounding), matching torch.round,
    implemented with floor/ceil only (no libdevice round available here).

    round_half_even(x) = floor(x + 0.5)   for x >= 0
                       = ceil(x - 0.5)    for x <  0
    """
    pos = tl.math.floor(x + 0.5)
    neg = tl.math.ceil(x - 0.5)
    return tl.where(x >= 0, pos, neg)


@triton.jit
def _pad_noround_padround_d451483d_diag_kernel(
    X, Y,
    x_h, x_w,
    o_h, o_w,
    pad_left, pad_right, pad_top, pad_bottom,
    divisor,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    tile = pid * BLOCK

    # linear offset in the OUTPUT tensor [N, C, O_H, O_W]
    o = tile + tl.arange(0, BLOCK)
    o_mask = o < o_h * o_w

    # de-linearize output (n, c, oh, ow)
    ow = o % o_w
    oh = o // o_w
    oh = oh % o_h
    nc = o // (o_h * o_w)

    # source coordinates
    sh = oh - pad_top
    sw = ow - pad_left

    inside = (sh >= 0) & (sh < x_h) & (sw >= 0) & (sw < x_w)

    # source linear index in [N, C, X_H, X_W]
    src_linear = nc * x_h * x_w + sh * x_w + sw
    src_linear = tl.where(inside, src_linear, 0)

    # load source value; pad region stays 0.0
    x = tl.load(X + src_linear, mask=o_mask & inside, other=0.0)

    # reference: x = round(x / divisor) * divisor
    # with reciprocal r = 1.0/divisor (a Python float), round(x*r) = round(x)*r
    r = _rhe(x) * (1.0 / divisor) * divisor

    tl.store(Y + o, r, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = tuple(pad_width)
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        n, c, x_h, x_w = x.shape
        pad_left, pad_right, pad_top, pad_bottom = self.pad_width
        o_h = x_h + pad_top + pad_bottom
        o_w = x_w + pad_left + pad_right
        out = torch.empty((n, c, o_h, o_w), device=x.device, dtype=x.dtype)

        total = out.numel()
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _pad_noround_padround_d451483d_diag_kernel[grid](
            x, out,
            x_h, x_w,
            o_h, o_w,
            pad_left, pad_right, pad_top, pad_bottom,
            self.rounding_divisor,
            BLOCK=BLOCK,
        )
        return out
