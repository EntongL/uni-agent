import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_gelu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # cos in fp32 (matches torch's fp16->fp32 cos), gelu in fp16.
    c32 = tl.cos(x.to(tl.float32))
    c = c32.to(tl.float16)
    out = 0.5 * c * (1.0 + tl.erf(c * 0.7071067811865476))
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _cos_gelu_kernel[grid](x, out, n, BLOCK=block)
        return out
