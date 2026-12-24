import torch
import torch.nn as nn
import triton
import triton.language as tl


def _resolve_round():
    """Find a Triton round-half-to-even callable (matching torch.round)."""
    for modname in (
        "triton.language.extra.cuda.libdevice",
        "triton.language.extra.libdevice",
        "triton.language.extra.cann.libdevice",
    ):
        try:
            import importlib
            mod = importlib.import_module(modname)
            fn = getattr(mod, "round", None)
            if fn is not None:
                return fn
        except Exception:
            pass
    return None


_TL_ROUND = _resolve_round()


@triton.jit
def _rhe(y):
    """Round-half-to-even (banker's rounding), matching torch.round."""
    if _TL_ROUND is not None:
        return _TL_ROUND(y)
    fl = tl.math.floor(y)
    fr = tl.math.ceil(y)
    # tie when y - fl == 0.5 exactly
    tie = (y - fl) == 0.5
    # non-tie: nearest integer
    nearest = tl.where(y >= fl + 0.5, fr, fl)
    # tie: round to the even one
    even = tl.where((fl % 2) == 0, fl, fr)
    return tl.where(tie, even, nearest)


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

    # reference: x = round(x / divisor) * divisor  ==  round(x * (1/divisor)) * divisor
    r = _rhe(x * (1.0 / divisor)) * divisor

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
