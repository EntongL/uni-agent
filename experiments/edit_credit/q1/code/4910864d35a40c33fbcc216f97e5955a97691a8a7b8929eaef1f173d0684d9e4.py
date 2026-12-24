import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clone_sigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.sigmoid(x)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_tensor):
        super().__init__()
        self.input_tensor = input_tensor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _clone_sigmoid_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
