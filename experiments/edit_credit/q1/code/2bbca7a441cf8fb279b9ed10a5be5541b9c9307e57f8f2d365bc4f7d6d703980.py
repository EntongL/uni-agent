import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_tanh_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
    e1 = tl.exp(2.0 * x)
    t1 = (e1 - 1.0) / (e1 + 1.0)
    e2 = tl.exp(2.0 * t1)
    y = (e2 - 1.0) / (e2 + 1.0)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _tanh_tanh_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
