import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_relu_kernel(x_ptr, out_ptr, n, shift, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    src = (offs - shift) % n
    x = tl.load(x_ptr + src, mask=mask, other=0.0)
    y = tl.maximum(x, 0.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, in_features):
        super().__init__()
        self.shift_amount = shift_amount
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        shift = self.shift_amount
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _roll_relu_kernel[grid](x, out, n, shift, BLOCK=BLOCK)
        return out
