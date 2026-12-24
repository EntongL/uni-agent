import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_padround_d451483d_kernel(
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

    x = tl.load(X + src_linear, mask=o_mask & inside, other=0.0)

    # torch.round == round-half-to-even.  Reproduce it for any divisor:
    #   q  = x / d
    #   f  = frac(q) = q - floor(q)   (in [0,1))
    #   tie: f == 0.5  -> pick even floor
    #   above tie (f > 0.5) -> ceil; below -> floor
    q = x / divisor
    fl = tl.floor(q)
    f = q - fl
    r = tl.where(f > 0.5, fl + 1.0, fl)
    r = tl.where(f == 0.5, tl.where((fl % 2.0) == 0.0, fl, fl + 1.0), r)
    r = r * divisor

    r = tl.where(o_mask & inside, r, 0.0)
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
        _pad_round_padround_d451483d_kernel[grid](
            x, out,
            x_h, x_w,
            o_h, o_w,
            pad_left, pad_right, pad_top, pad_bottom,
            self.rounding_divisor,
            BLOCK=BLOCK,
        )
        return out
