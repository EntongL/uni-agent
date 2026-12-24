import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_mask_kernel(x_ptr, out_ptr, threshold, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # SiLU(x) = x * sigmoid(x)
    sigmoid_x = tl.sigmoid(x)
    silu = x * sigmoid_x
    eq_mask = tl.where(x == threshold, 1.0, 0.0)
    result = silu * eq_mask
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _silu_mask_kernel[grid](x, out, self.threshold, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
