import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_sub_kernel(X, SUB, OUT,
                     n_rows, IN_FEATURES,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    offs_in = col_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs_in < IN_FEATURES
    base = row * IN_FEATURES
    x = tl.load(X + base + offs_in, mask=mask)
    s = tl.load(SUB + offs_in, mask=mask)
    silu = x * tl.sigmoid(x)
    out = silu - s
    tl.store(OUT + base + offs_in, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.sub = nn.Parameter(torch.randn(in_features))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_rows = x.shape[0]
        IN_FEATURES = self.in_features
        BLOCK_SIZE = 128
        n_col_blocks = triton.cdiv(IN_FEATURES, BLOCK_SIZE)
        _silu_sub_kernel[(n_rows, n_col_blocks)](x, self.sub, out, n_rows, IN_FEATURES,
                                                 BLOCK_SIZE=BLOCK_SIZE)
        return out
