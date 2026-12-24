import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_shift_kernel(X, Out, MinVal, MaxVal, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.minimum(tl.maximum(x, MinVal), MaxVal) - MinVal
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, min_value, max_value):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _clamp_shift_kernel[grid](
            x, out, self.min_value, self.max_value, n, BLOCK=block,
        )
        return out
