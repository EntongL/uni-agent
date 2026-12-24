import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_gelu_kernel(X, Out, ClipValue, MaxValue, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, ClipValue), MaxValue)
    # GELU tanh approximation
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    y = 0.5 * x * (1.0 + tl.math.tanh(inner))
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, max_value):
        super().__init__()
        self.clip_value = clip_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (256,)
        _clip_gelu_kernel[grid](
            x, out, self.clip_value, self.max_value, n,
            BLOCK=1024,
            num_warps=4,
        )
        return out
