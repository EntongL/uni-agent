import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_logical_and_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    sig = tl.sigmoid(x)
    result = (sig > 0) & (y > 0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()

    def forward(self, x):
        y = torch.rand_like(x)
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _sigmoid_logical_and_kernel[grid](x, y, out, n_elements, BLOCK=BLOCK)
        return out
