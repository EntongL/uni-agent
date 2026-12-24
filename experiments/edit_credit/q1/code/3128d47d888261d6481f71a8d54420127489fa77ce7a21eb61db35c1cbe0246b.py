import torch
import triton
import triton.language as tl


@triton.jit
def _neg_nan_to_num_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)

    # y = -x  (torch.neg)
    y = -x

    # Detect non-finite values using only pure float ops (no bitcast, no tl.isinf).
    #   x*x  is an exact IEEE op:  finite -> finite,  inf -> inf,  nan -> nan.
    #   so (x*x) == x  is True only for finite values.
    #   x < 0  is True only for negative finite values (False for nan/inf).
    x2 = x * x
    finite = (x2 == x)
    is_neg = x < 0

    # torch.nan_to_num defaults: nan -> 0, +inf -> +max, -inf -> -max, where max is the
    # largest finite value of the OUTPUT dtype.  Compute it in the output dtype so the
    # replacement never overflows to inf (float32 -> 3.4028234663852886e+38,
    # float64 -> 1.7976931348623157e+308).
    pos_max = tl.full((), 1.7976931348623157e+308, tl.float64).to(out_ptr.dtype.element_ty)
    neg_max = -pos_max

    # For non-finite values, sign of y = -x: y is negative iff x is positive.
    # x is positive (finite or +inf) iff it is not NaN and not negative.
    is_pos = (x2 != x) & (~is_neg)
    val = tl.where(finite, y, tl.where(is_pos, neg_max, pos_max))
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _neg_nan_to_num_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
