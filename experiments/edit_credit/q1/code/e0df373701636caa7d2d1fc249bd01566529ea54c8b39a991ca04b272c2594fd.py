import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_cos_kernel(x_ptr, out_ptr, n_elements,
                    comparison_value, cos_scaling_factor,
                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.where(x > comparison_value, 1.0, 0.0)
    result = tl.cos(result * cos_scaling_factor)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, comparison_value, cos_scaling_factor):
        super().__init__()
        self.comparison_value = comparison_value
        self.cos_scaling_factor = cos_scaling_factor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gt_cos_kernel[grid](
            x, out, n_elements,
            self.comparison_value, self.cos_scaling_factor,
            BLOCK=BLOCK,
        )
        return out
