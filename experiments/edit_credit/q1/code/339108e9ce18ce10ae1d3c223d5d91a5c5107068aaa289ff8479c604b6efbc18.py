import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_minimum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sqrt(tl.maximum(1.0 - x * x, 0.0))
    y = tl.minimum(tl.atan2(s, x), 0.5)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _acos_minimum_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
