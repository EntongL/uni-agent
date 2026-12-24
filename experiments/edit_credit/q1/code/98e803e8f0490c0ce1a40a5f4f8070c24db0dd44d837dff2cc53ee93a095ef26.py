import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _einsum_triu_kernel(x_ptr, y_ptr, out_ptr,
                        D0, D1, D2,
                        X0, X1, Y0, Y1,
                        SX0: tl.constexpr, SX1: tl.constexpr, SX2: tl.constexpr,
                        SY0: tl.constexpr, SY1: tl.constexpr, SY2: tl.constexpr,
                        B: tl.constexpr):
    # Output is 3-D with dims (D0, D1, D2). Output axis m has label Lm.
    # SXm = x-axis index for Lm (-1 if Lm not in x); SYm = y-axis index for Lm.
    # x is 2-D (X0, X1); y is 2-D (Y0, Y1).
    # value(o0,o1,o2) = x[xi] * y[yi]
    #   xi: for x-axis a, coordinate = o_m where SXm == a
    #   yi: for y-axis a, coordinate = o_m where SYm == a
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    pid2 = tl.program_id(2)

    o0 = pid0 * B + tl.arange(0, B)
    o1 = pid1 * B + tl.arange(0, B)
    o2 = pid2 * B + tl.arange(0, B)

    # gather the output coordinate that feeds each x-axis
    if SX0 == 0:
        xa0 = o0
    elif SX1 == 0:
        xa0 = o1
    else:
        xa0 = o2
    if SX0 == 1:
        xa1 = o0
    elif SX1 == 1:
        xa1 = o1
    else:
        xa1 = o2
    if SY0 == 0:
        ya0 = o0
    elif SY1 == 0:
        ya0 = o1
    else:
        ya0 = o2
    if SY0 == 1:
        ya1 = o0
    elif SY1 == 1:
        ya1 = o1
    else:
        ya1 = o2

    x_idx = xa0[:, None, None] * X1 + xa1[None, None, :]
    y_idx = ya0[:, None, None] * Y1 + ya1[None, None, :]

    # masks: each gathered coord must be within its source dim
    mx0 = (xa0 < X0)[:, None, None]
    mx1 = (xa1 < X1)[None, None, :]
    my0 = (ya0 < Y0)[:, None, None]
    my1 = (ya1 < Y1)[None, None, :]

    x_val = tl.load(x_ptr + x_idx, mask=mx0 & mx1, other=0.0)
    y_val = tl.load(y_ptr + y_idx, mask=my0 & my1, other=0.0)

    result = x_val * y_val  # (B, B, B) in output coord order (o0, o1, o2)

    # torch.triu on a 3-D tensor zeroes where row > col of the LAST two dims
    triu_mask = o1[None, :, None] <= o2[None, None, :]
    result = tl.where(triu_mask, result, 0.0)

    out_off = (o0[:, None, None] * D1 + o1[None, :, None]) * D2 + o2[None, None, :]
    mo = (o0 < D0)[:, None, None] & (o1 < D1)[None, :, None] & (o2 < D2)[None, None, :]
    tl.store(out_ptr + out_off, result, mask=mo)


class ModelNew(nn.Module):
    def __init__(self, einsum_str):
        super().__init__()
        self.einsum_str = einsum_str
        lhs, rhs = einsum_str.split("->")
        terms = lhs.split(",")
        x_labels = terms[0]
        y_labels = terms[1]
        out_labels = rhs
        x_axis_of = {ch: i for i, ch in enumerate(x_labels)}
        y_axis_of = {ch: i for i, ch in enumerate(y_labels)}
        self.sx = [x_axis_of.get(ch, -1) for ch in out_labels]
        self.sy = [y_axis_of.get(ch, -1) for ch in out_labels]
        self.out_labels = list(out_labels)
        self.x_axis_of = x_axis_of
        self.y_axis_of = y_axis_of

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        xs = x.shape
        ys = y.shape
        # size of each output label
        sizes = []
        for m, ch in enumerate(self.out_labels):
            if self.sx[m] >= 0:
                sizes.append(xs[self.sx[m]])
            else:
                sizes.append(ys[self.sy[m]])
        D0, D1, D2 = sizes
        out = torch.empty((D0, D1, D2), device=x.device, dtype=x.dtype)
        B = 16
        grid = (triton.cdiv(D0, B), triton.cdiv(D1, B), triton.cdiv(D2, B))
        _einsum_triu_kernel[grid](
            x, y, out, D0, D1, D2,
            xs[0], xs[1], ys[0], ys[1],
            SX0=self.sx[0], SX1=self.sx[1], SX2=self.sx[2],
            SY0=self.sy[0], SY1=self.sy[1], SY2=self.sy[2],
            B=B,
        )
        return out
