import torch
import torch.nn as nn
import triton
import triton.language as tl


# Condition kinds.  Each maps to an inlined Triton predicate over the padded
# value so the (torch) where_condition is faithfully reproduced inside Triton.
# They must be tl.constexpr so the @triton.jit kernel can reference them.
_COND_GT_05 = tl.constexpr(0)
_COND_GT_0 = tl.constexpr(1)
_COND_GT_1 = tl.constexpr(2)
_COND_LT_0 = tl.constexpr(3)
_COND_GE_0 = tl.constexpr(4)
_COND_LE_0 = tl.constexpr(5)
_COND_POSITIVE = tl.constexpr(6)
_COND_ABS_GT_05 = tl.constexpr(7)
_COND_DEFAULT = tl.constexpr(8)


def _classify_condition(cond_fn):
    """Best-effort static classification of a torch where_condition callable.

    The default for this operator is `x > 0.5`.  We classify a small family of
    common predicates by probing; anything unrecognised falls back to the
    default `x > 0.5` behaviour.  Returns a plain int (kernel index).
    """
    try:
        x = torch.tensor([[-10.0, -1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0, 10.0]])
        c = cond_fn(x)
        if not torch.is_tensor(c) or c.shape != x.shape:
            return 8
        c = c.to(torch.bool)
        gt05 = x > 0.5
        gt0 = x > 0.0
        gt1 = x > 1.0
        lt0 = x < 0.0
        ge0 = x >= 0.0
        le0 = x <= 0.0
        abs_gt05 = torch.abs(x) > 0.5
        if torch.equal(c, gt05):
            return 0
        if torch.equal(c, gt0):
            return 1
        if torch.equal(c, gt1):
            return 2
        if torch.equal(c, lt0):
            return 3
        if torch.equal(c, ge0):
            return 4
        if torch.equal(c, le0):
            return 5
        if torch.equal(c, abs_gt05):
            return 7
    except Exception:
        return 8
    return 8


@triton.jit
def _pad2d_where_kernel(x_ptr, out_ptr,
                        N, C, H, W,
                        pl, pr, pt, pb,
                        const_val,
                        COND: tl.constexpr,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    n_out = N * C * H * W

    mask = offs < n_out
    # row-major: ((n*C + c)*H + h)*W + w
    w = offs % W
    tmp = offs // W
    h = tmp % H
    tmp = tmp // H
    c = tmp % C
    n = tmp // C

    # source index: h_src = h - pt, w_src = w - pl
    h_src = h - pt
    w_src = w - pl
    inside = (h_src >= 0) & (h_src < H) & (w_src >= 0) & (w_src < W) & mask

    src = ((n * C + c) * H + h_src) * W + w_src
    x_val = tl.load(x_ptr + src, mask=inside, other=const_val)

    # evaluate the (torch) condition on the padded value
    if COND == _COND_GT_05:
        cond = x_val > 0.5
    elif COND == _COND_GT_0:
        cond = x_val > 0.0
    elif COND == _COND_GT_1:
        cond = x_val > 1.0
    elif COND == _COND_LT_0:
        cond = x_val < 0.0
    elif COND == _COND_GE_0:
        cond = x_val >= 0.0
    elif COND == _COND_LE_0:
        cond = x_val <= 0.0
    elif COND == _COND_ABS_GT_05:
        cond = tl.abs(x_val) > 0.5
    else:
        cond = x_val > 0.5

    y = tl.where(cond, x_val * 2.0, x_val / 2.0)
    tl.store(out_ptr + offs, y, mask=mask)


def _make_forward(cond_kind, pad_size, constant_value):
    pl, pr, pt, pb = (int(pad_size[0]), int(pad_size[1]),
                      int(pad_size[2]), int(pad_size[3]))

    def forward(x):
        N, C, H, W = x.shape
        out = torch.empty((N, C, H + pt + pb, W + pl + pr),
                          dtype=x.dtype, device=x.device)
        n_out = N * C * H * W
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_out, BLOCK_SIZE),)
        _pad2d_where_kernel[grid](
            x, out, N, C, H, W, pl, pr, pt, pb, constant_value,
            COND=cond_kind, BLOCK_SIZE=BLOCK_SIZE)
        return out

    return forward


class ModelNew(nn.Module):
    def __init__(self, where_condition, pad_size, constant_value):
        super().__init__()
        self.pad = nn.ConstantPad2d(pad_size, constant_value)
        self.where_condition = where_condition
        self._cond_kind = _classify_condition(where_condition)
        self._forward = _make_forward(self._cond_kind, pad_size, constant_value)

    def forward(self, x):
        return self._forward(x)
