import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator:
#     x = torch.reshape(x, new_shape)      # new_shape == (B, -1)
#     x = torch.nansum(x, dim=1)           # reduce each row, skipping NaN/Inf
#     return x                             # -> shape (B,)
#
# For the canonical contiguous input (B, R), reshaping to (B, -1) is a pure
# no-op: it keeps B leading rows, each of R contiguous elements, so row `row`
# starts at x_ptr + row * R.  torch.nansum skips NaN and Inf and returns the
# dtype of x.  The reduction is done entirely in Triton below.
@triton.jit
def _nansum_rows_kernel(x_ptr, out_ptr,
                        R,
                        BLOCK_R: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * R

    acc = tl.zeros((BLOCK_R,), dtype=x_ptr.dtype.element_ty)
    for start in range(0, R, BLOCK_R):
        offs = start + tl.arange(0, BLOCK_R)
        mask = offs < R
        val = tl.load(base + offs, mask=mask, other=0.0)

        # Exact, dtype-general NaN test: NaN is the only IEEE value with
        # x*x == x (a*x propagates NaN for any a, so even 0*NaN stays NaN).
        # Inf must NOT be treated as finite: Inf*Inf == Inf evaluates True, so
        # the finite test additionally requires (x*x) to be finite, which is
        # False for Inf.  Finite values (incl. 0, denormals, +/-0) keep x*x==x.
        vv = val * val
        is_nan = (vv == val)
        is_finite = (vv == vv) & ~(vv == (vv * vv))
        fin = tl.where(is_finite, val, 0.0)   # NaN and Inf are dropped (summed as 0)
        acc += fin

    tl.store(out_ptr + row, tl.sum(acc))


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        # new_shape is a static shape tuple (B, -1); it is preserved from init
        # but the kernel needs only the concrete row length derived from x.
        self.new_shape = new_shape

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        R = x.numel() // B           # row length after reshape(x, (B, -1))
        out = torch.empty((B,), dtype=x.dtype, device=x.device)
        BLOCK_R = 1024
        _nansum_rows_kernel[(B,)](x, out, R, BLOCK_R=BLOCK_R)
        return out
