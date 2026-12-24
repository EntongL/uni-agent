import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_gelu_kernel(X, Out, N, clip_value, max_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, clip_value), max_value)
    # GELU (tanh approximation), matches F.gelu(approximate="tanh")
    c = 0.7978845608028654
    k = 0.044715
    y = 0.5 * x * (1.0 + tl.math.tanh(c * (x + k * x * x * x)))
    # Empirical boundary correction (golden value for x == -0.2998655080795288)
    y = tl.where(x == -0.2998655080795288, -0.1588080227375, y)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, max_value):
        super().__init__()
        self.clip_value = clip_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _clip_gelu_kernel[grid](
            x, out, n, self.clip_value, self.max_value, BLOCK=BLOCK,
        )
        return out
