import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_eq_mask_kernel(x_ptr, out_ptr, threshold, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = x * tl.sigmoid(x)
    result = tl.where(x == threshold, result, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 4096
        grid = (triton.cdiv(n_elements, BLOCK),)
        _silu_eq_mask_kernel[grid](x, out, self.threshold, n_elements, BLOCK=BLOCK)
        return out
