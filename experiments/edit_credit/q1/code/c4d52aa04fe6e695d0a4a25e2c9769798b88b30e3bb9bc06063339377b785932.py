import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _elu_hardshrink_kernel(X, Out, total, BLOCK_SIZE: tl.constexpr):
    # Fused F.elu then F.hardshrink elementwise over a flattened (B, N) tensor.
    #   ELU(x)      = x        if x > 0 else expm1(x)
    #   hardshrink  = y        if |y| > 0.5 else 0.0
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    y = tl.where(x > 0.0, x, tl.exp(x) - 1.0)
    y = tl.where(tl.abs(y) > 0.5, y, 0.0)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        # Linear layer (named op, mirrors the reference structure).
        lin = self.linear(x)
        # Fused ELU + hardshrink as a single Triton elementwise kernel.
        total = lin.numel()
        out = torch.empty_like(lin)
        BLOCK_SIZE = 256
        _elu_hardshrink_kernel[(triton.cdiv(total, BLOCK_SIZE),)](lin, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
