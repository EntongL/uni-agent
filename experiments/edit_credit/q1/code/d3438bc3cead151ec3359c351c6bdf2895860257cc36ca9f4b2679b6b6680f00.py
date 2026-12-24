import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_isinf_kernel(X_DIV, OUT,
                      n_elements,
                      divisor,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_DIV + offsets, mask=mask)
    result = x / divisor
    # Check for inf by bit-casting: float32 inf has exponent=0xFF, mantissa=0
    # +inf = 0x7F800000, -inf = 0xFF800000
    # Abs of bit pattern: (bits & 0x7FFFFFFF) == 0x7F800000
    bits = result.to(tl.int32, bitcast=True)
    abs_bits = bits & 0x7FFFFFFF
    is_inf = (abs_bits == 0x7F800000)
    tl.store(OUT + offsets, is_inf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, threshold):
        super().__init__()
        self.divisor = divisor
        self.threshold = threshold

    def forward(self, x):
        x_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        out = torch.empty(x_flat.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _div_isinf_kernel[grid](
            x_flat, out,
            n_elements,
            self.divisor,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(x_shape)
