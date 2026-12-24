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

    # Detect non-finite values via the IEEE bit pattern (no tl.isinf/tl.isfinite).
    #   x & x == x  is True for every non-NaN value (finite and inf) and False for NaN.
    #   x < 0        is True only for negative finite values (False for nan/inf).
    # A value is non-finite iff it is not NaN but also not a finite negative/positive,
    # i.e. (x & x == x) is True while (x < 0) is False and (x > 0) is False.
    not_nan = (x & x) == x
    is_neg = x < 0
    is_pos = x > 0
    finite = not_nan & (is_neg | is_pos)

    # torch.nan_to_num defaults: nan -> 0, +inf -> +max, -inf -> -max
    # (max = 3.4028234663852886e+38 for float32)
    pos_max = 3.4028234663852886e+38
    neg_max = -3.4028234663852886e+38

    # For non-finite values, sign of y = -x: y is negative iff x is positive.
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
