import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr,
                        D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr,
                        D3: tl.constexpr,
                        R: tl.constexpr):
    # out[i0, 0, i2, i3] = sigmoid(max over j of x[i0, j, i2, i3]).
    # The reference reduces torch.max(x, dim=1) over the dim-1 (j) axis, so the
    # max is over the D1 contiguous j-rows for every (i0, i2, i3).
    # Launch grid is a fixed 256 programs (never above the 65535 coreDim limit);
    # each program strides over its share of the D0*D2 output rows.  The i3 axis
    # is looped one element at a time and the j reduction is a scalar tl.max over
    # a single [D1] row, so on-chip buffer (UB) pressure stays tiny.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    j_offs = tl.arange(0, D1)

    for r in tl.range(pid, R, npg):
        i0 = r // D2
        i2 = r % D2
        for i3 in tl.range(0, D3):
            ptrs = x_ptr + (i0 * D1 + j_offs) * D2 * D3 + i2 * D3 + i3
            val = tl.load(ptrs, mask=j_offs < D1, other=float("-inf"))
            acc = tl.max(val, 0)
            sig = 1.0 / (1.0 + tl.exp(-acc))
            tl.store(out_ptr + (i0 * D2 + i2) * D3 + i3,
                     sig.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        D0, D1, D2, D3 = x.shape
        out = torch.empty((D0, 1, D2, D3), dtype=x.dtype, device=x.device)
        R = D0 * D2
        # Fixed grid of 256 programs (<= 65535) regardless of tensor size; each
        # program loops over its share of the D0*D2 rows, so every output is
        # written and the reduction still covers the full dim-1 (j) axis.
        grid = (256,)
        _max_sigmoid_kernel[grid](x, out, D0, D1, D2, D3, R)
        return out
