import torch
import torch.nn as nn
import triton
import triton.language as tl


# Sort-then-nansum along an axis is mathematically identical to nansum along
# that axis (sum is permutation invariant and nansum discards NaNs), so the
# reduction below computes the operator exactly. The heavy reduction runs in
# Triton; permute/reshape are layout views only.
@triton.jit
def _nansum_rows_kernel(
    x_ptr, out_ptr,
    L,                 # reduction (last) dim length
    BLOCK_L: tl.constexpr,
):
    row = tl.program_id(0)
    base = row.to(tl.int64) * L
    offs = tl.arange(0, BLOCK_L)
    acc = tl.zeros((BLOCK_L,), dtype=x_ptr.dtype.element_ty)
    for j in tl.range(0, L, BLOCK_L):
        col = j + offs
        m = col < L
        v = tl.load(x_ptr + base + col, mask=m, other=0.0)
        v = tl.where(v != v, 0.0, v)  # NaN -> 0
        acc += v
    s = tl.sum(acc)
    tl.store(out_ptr + row, s)


class ModelNew(nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        x = x.contiguous()
        ax = self.axis
        nd = x.dim()

        # Move target axis to the last position (layout view + one contiguous
        # copy so the reduced dim is contiguous), then 2D (O, L) reduction.
        rev = list(range(nd))
        rev.remove(ax)
        perm_in = rev + [ax]
        x_p = x.permute(perm_in).contiguous()

        sp = list(x_p.shape)
        L = sp[-1]
        O = 1
        for s in sp[:-1]:
            O *= s
        x2 = x_p.reshape(O, L)

        out2 = torch.empty((O,), device=x.device, dtype=x.dtype)
        BLOCK_L = max(16, triton.next_power_of_2(L))
        _nansum_rows_kernel[(O,)](x2, out2, L, BLOCK_L=BLOCK_L)

        out_shape = list(x.shape)
        del out_shape[ax]
        return out2.reshape(out_shape)
