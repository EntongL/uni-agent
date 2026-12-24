import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_sigmoid_kernel(x_ptr, out_ptr, threshold, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    ge = tl.where(x >= threshold, 1.0, 0.0)
    y = tl.sigmoid(ge)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold, in_features, out_features):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _ge_sigmoid_kernel[grid](x, out, self.threshold, n_elements, BLOCK=BLOCK)
        return out
