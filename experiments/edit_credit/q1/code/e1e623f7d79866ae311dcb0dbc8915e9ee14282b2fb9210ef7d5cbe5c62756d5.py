import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_ge_kernel(x_ptr, out_ptr, threshold, comparison_value, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.maximum(x, threshold)
    result = x >= comparison_value
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold, comparison_value):
        super().__init__()
        self.threshold = threshold
        self.comparison_value = comparison_value

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _clamp_min_ge_kernel[grid](
            x, out, self.threshold, self.comparison_value, n_elements, BLOCK=BLOCK
        )
        return out
