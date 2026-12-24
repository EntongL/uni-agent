import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_gelu_kernel(X, Out, N, clip_value, max_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, clip_value), max_value)
    # GELU tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    c0 = 0.7978845608028654
    c1 = 0.044715
    inner = c0 * (x + c1 * x * x * x)
    t = tl.exp(2.0 * inner)
    tanh = (t - 1.0) / (t + 1.0)
    out = 0.5 * x * (1.0 + tanh)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, max_value):
        super().__init__()
        self.clip_value = clip_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        _clip_gelu_kernel[grid](
            x, out, n, self.clip_value, self.max_value, BLOCK=block,
        )
        return out
