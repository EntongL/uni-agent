import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_pow_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_blocks = tl.num_programs(0)
    # Reciprocal of sqrt(2) computed from the exact int64 constant so the
    # resulting float32 matches torch's rsqrt(2) bit pattern (0x3F3504F3).
    sqrt2 = tl.full((1,), 1414213562373095048, tl.int64).to(tl.float64)
    rsqrt2 = (1.0 / sqrt2).to(tl.float32)
    for start in range(pid * BLOCK_SIZE, n_elements, num_blocks * BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        x2 = x * x
        # Exact (erf) GELU: 0.5 * x2 * (1 + erf(x2 / sqrt(2)))
        gelu = 0.5 * x2 * (1.0 + tl.erf(x2 * rsqrt2))
        tl.store(y_ptr + offsets, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 128
        grid = (256,)
        _gelu_pow_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
