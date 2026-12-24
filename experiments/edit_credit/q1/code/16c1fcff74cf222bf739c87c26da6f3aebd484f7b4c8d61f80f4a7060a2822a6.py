import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_pow_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    num_blocks = tl.num_programs(0)
    pid = tl.program_id(0)
    for start in range(pid, n_elements, num_blocks * BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        x2 = x * x
        sqrt2_over_sqrt_pi = 0.7978845608028653559
        c0 = 0.044715
        t = x2 * (sqrt2_over_sqrt_pi * (1.0 + c0 * x2 * x2))
        z = 1.0 / (1.0 + tl.exp(-2.0 * t))
        gelu = 0.5 * x2 * (1.0 + z)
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
