import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_expm1_kernel(X, OUT, total, BLOCK_SIZE: tl.constexpr):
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
        # linear step: faithful reuse of the reference module's own nn.Linear
        lin = self.linear(x)
        # fused silu -> expm1 elementwise chain in Triton
        out = torch.empty_like(lin)
        total = lin.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _silu_expm1_kernel[grid](lin, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
