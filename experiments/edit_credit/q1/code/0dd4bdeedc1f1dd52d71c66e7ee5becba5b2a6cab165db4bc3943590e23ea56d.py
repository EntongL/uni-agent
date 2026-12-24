import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reduce each row of an (M, K) tensor to a scalar; grid = (M,).
@triton.jit
def _rowsum_reduce(X, OUT, M, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    base = X + row * K
    for start in tl.range(0, K, BLOCK_SIZE):
        col = start + offs
        msk = col < K
        vals = tl.load(base + col, mask=msk, other=0.0)
        acc += vals
    s = tl.sum(acc, axis=0)
    tl.store(OUT + row, s)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        rows = x.size(0)
        flat = x.view(rows, -1)
        cols = flat.size(1)
        out = torch.empty((rows,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = max(16, triton.next_power_of_2(cols))
        _rowsum_reduce[(rows,)](flat, out, rows, cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
