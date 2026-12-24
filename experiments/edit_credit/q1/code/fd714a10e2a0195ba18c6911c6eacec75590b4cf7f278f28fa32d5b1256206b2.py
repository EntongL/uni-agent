import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_clamp_kernel(x_ptr, out_ptr, n_elements, in_features, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.maximum(x, 0.0)
    y = tl.maximum(y, in_features)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _relu_clamp_kernel[grid](x, out, n_elements, self.in_features, BLOCK=BLOCK)
        return out
