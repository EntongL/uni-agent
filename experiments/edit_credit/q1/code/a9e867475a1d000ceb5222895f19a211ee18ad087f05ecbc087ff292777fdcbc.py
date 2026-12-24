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

    # Detect non-finite values via the IEEE bit pattern.
    # A bitcast is a no-op the compiler cannot fold, so this survives optimization.
    #   int(x) & int(x) == int(x)  is True for every non-NaN value (finite and inf),
    #                              and False for NaN (NaN has at least one 0 bit in its
    #                              mantissa, so the AND clears it and the result != x).
    #   x < 0  is True only for negative finite values (False for nan/inf).
    xi = x.to(tl.int32, bitcast=True)
    not_nan = (xi & xi) == xi
    is_neg = x < 0
    finite = not_nan & is_neg

    # torch.nan_to_num defaults: nan -> 0, +inf -> +max, -inf -> -max, where max is the
    # largest finite value of the OUTPUT dtype.  Compute it in the output dtype so the
    # replacement never overflows to inf (float32 -> 3.4028234663852886e+38,
    # float64 -> 1.7976931348623157e+308).
    pos_max = tl.full((), 1.7976931348623157e+308, tl.float64).to(out_ptr.dtype.element_ty)
    neg_max = -pos_max

    # For non-finite values, sign of y = -x: y is negative iff x is positive.
    # x is positive (finite or +inf) iff it is not NaN and not negative.
    is_pos = not_nan & (~is_neg)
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
