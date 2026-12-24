import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_sub_kernel(X, Out, N, MIN_V, MAX_V, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, MIN_V), MAX_V)
    x = x - MIN_V
    tl.store(Out + offs, x, mask=mask)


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
        _clamp_sub_kernel[grid](
            x, out, n, self.min_value, self.max_value, BLOCK=block
        )
        return out
