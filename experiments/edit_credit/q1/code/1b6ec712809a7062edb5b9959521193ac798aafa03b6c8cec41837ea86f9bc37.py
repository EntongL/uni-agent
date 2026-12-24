import torch
import triton
import triton.language as tl


@triton.jit
def _neg_nan_to_num_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)

    # y = -x
    y = -x

    # Detect non-finite values without tl.isinf/tl.isfinite:
    #   finite -> y*y finite ;  inf -> inf ;  nan -> nan
    # so (y*y) == y is True only for finite values.
    y2 = y * y
    finite = (y2 == y)

    # Sign of the (finite) value: y < 0 is False for nan/inf, True for negative finite.
    neg = y < 0

    # torch.nan_to_num defaults: nan -> 0, +inf -> +max, -inf -> -max
    # (max = 3.4028234663852886e+38 for float32)
    pos_max = 3.4028234663852886e+38
    neg_max = -3.4028234663852886e+38

    val = tl.where(finite, y, tl.where(neg, neg_max, pos_max))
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
