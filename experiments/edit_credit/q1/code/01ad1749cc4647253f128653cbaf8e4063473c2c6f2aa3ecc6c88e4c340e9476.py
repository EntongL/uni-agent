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
    # GELU (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    out = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))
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
