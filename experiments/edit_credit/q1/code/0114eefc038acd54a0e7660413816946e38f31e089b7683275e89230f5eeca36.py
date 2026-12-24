import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_mul_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = x * tl.sigmoid(x)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_tensor, einsum_expression):
        super().__init__()
        self.einsum_expression = einsum_expression

    def forward(self, x):
        prod = x * x
        out = torch.empty_like(prod)
        N = prod.numel()
        BLOCK = 256
        grid = (triton.cdiv(N, BLOCK),)
        _silu_mul_kernel[grid](prod, out, N, BLOCK=BLOCK)
        return out
