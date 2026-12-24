import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_ceil_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    # NaN is not equal to itself
    is_nan = (x != x).to(x.dtype)
    result = tl.ceil(is_nan)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 4096
        grid = (triton.cdiv(n, BLOCK),)
        _isnan_ceil_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
