import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_clamp_min_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr, CLAMP_MIN: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask)
    exp_2x = tl.exp(2.0 * x)
    y = (exp_2x - 1.0) / (exp_2x + 1.0)
    y = tl.maximum(y, CLAMP_MIN)
    tl.store(out_ptr + offset, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, clamp_min_value):
        super().__init__()
        self.clamp_min_value = float(clamp_min_value)

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 64
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_clamp_min_kernel[grid](
            x, out, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
            CLAMP_MIN=self.clamp_min_value,
            num_warps=4,
        )
        return out
