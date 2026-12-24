import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_div_kernel(X_PTR, OUT_PTR, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_PTR + offsets, mask=mask)
    # Detect infinity by checking if absolute value comparison overflow works
    # inf == inf is True, -inf == -inf is True
    # Use: x is inf if (x > 0 and x * 0.0 != 0.0) is wrong...
    # Simplest reliable: compare with large value won't work for inf
    # Use bitcast: float32 inf = 0x7F800000, -inf = 0xFF800000
    x_bits = x.to(tl.int32, bitcast=True)
    # IEEE 754: inf has exponent all 1s and mantissa 0
    # For float32: bits & 0x7FFFFFFF == 0x7F800000
    abs_bits = x_bits & 0x7FFFFFFF
    isinf = (abs_bits == 0x7F800000)
    res = isinf.to(tl.float32) / 2.0
    tl.store(OUT_PTR + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isinf_div_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
