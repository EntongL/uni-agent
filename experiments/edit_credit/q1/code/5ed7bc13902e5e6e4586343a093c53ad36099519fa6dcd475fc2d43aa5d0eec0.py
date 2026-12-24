import torch
from torch import nn
import triton
import triton.language as tl


@triton.jit
def _gt_div_logical_and_kernel(x_ptr, out_ptr, n_elements, divisor, threshold, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    greater = x > threshold
    divided = x / divisor
    result = greater & (divided != 0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, threshold):
        super().__init__()
        self.divisor = divisor
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gt_div_logical_and_kernel[grid](
            x, out, n_elements, self.divisor, self.threshold, BLOCK=BLOCK
        )
        return out
