import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _elu_kernel(X, Out, total, BLOCK_SIZE: tl.constexpr):
    # F.elu elementwise: y = x if x > 0 else expm1(x)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    y = tl.where(x > 0.0, x, tl.exp(x) - 1.0)
    tl.store(Out + offs, y, mask=mask)


@triton.jit
def _hardshrink_kernel(X, Out, total, BLOCK_SIZE: tl.constexpr):
    # F.hardshrink elementwise: y = x if |x| > 0.5 else 0.0
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    y = tl.where(tl.abs(x) > 0.5, x, 0.0)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        # Linear projection (named op; mirrors the reference F.linear call).
        lin = F.linear(x, self.linear.weight, self.linear.bias)
        total = lin.numel()
        BLOCK_SIZE = 256

        elu = torch.empty_like(lin)
        _elu_kernel[(triton.cdiv(total, BLOCK_SIZE),)](lin, elu, total, BLOCK_SIZE=BLOCK_SIZE)

        out = torch.empty_like(lin)
        _hardshrink_kernel[(triton.cdiv(total, BLOCK_SIZE),)](elu, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
