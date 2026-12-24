import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_gelu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask).to(tl.float32)
    # cos in fp32, then round to bf16 to match the reference's per-op bf16 rounding
    c = tl.cos(x).to(tl.bfloat16).to(tl.float32)
    # GELU (erf form) in fp32, then round to bf16
    y = 0.5 * c * (1.0 + tl.math.erf(c * 0.70710678118654752440))
    tl.store(Out + offs, y.to(Out.dtype.element_ty), mask=mask)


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
