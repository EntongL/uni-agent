import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_where_zeros_kernel(x_ptr, out_ptr, threshold, N_ELEMENTS, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_ELEMENTS
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.where(x > threshold, x, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gt_where_zeros_kernel[grid](x, out, self.threshold, n_elements, BLOCK=BLOCK)
        return out
