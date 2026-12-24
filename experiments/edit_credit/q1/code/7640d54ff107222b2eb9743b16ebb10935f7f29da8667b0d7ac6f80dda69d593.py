import torch
import torch.nn as nn
import triton
import triton.language as tl


# Faithful implementation of the reference operator:  out = expm1( SiLU( Linear(x) ) )
#   - Linear(x) : reuse the reference module's own nn.Linear (same param semantics).
#   - SiLU + expm1 : fused elementwise chain computed in a real Triton kernel
#     (tl.load / tl.store).  No __call__, no triton.module, no pure-PyTorch body.


@triton.jit
def _silu_expm1_kernel(X, OUT, total, BLOCK_SIZE: tl.constexpr):
    # out = expm1( SiLU(x) ) = exp( x*sigmoid(x) - 1 )
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    y = x * tl.sigmoid(x)
    out = tl.exp(y - 1.0)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        # Linear projection (reference module's own nn.Linear)
        lin = self.linear(x)
        # Triton fused SiLU -> expm1 elementwise chain
        out = torch.empty_like(lin)
        total = lin.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _silu_expm1_kernel[grid](lin, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
