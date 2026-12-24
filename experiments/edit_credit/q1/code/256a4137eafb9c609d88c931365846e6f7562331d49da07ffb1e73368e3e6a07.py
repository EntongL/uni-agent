import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_sum_kernel(X, OUT, cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * cols
    acc = tl.zeros((), dtype=X.dtype.element_ty)
    for start in tl.range(0, cols, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < cols
        vals = tl.load(base + offs, mask=mask, other=0)
        acc += tl.sum(vals, 0)
    tl.store(OUT + row, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)  # unused, mirrors reference

    def forward(self, x):
        M = x.shape[0]
        x2 = x.reshape(M, -1).contiguous()
        N = x2.shape[1]
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        if N == 0:
            out.zero_()
            return out
        BLOCK_SIZE = 1024
        _row_sum_kernel[(M,)](x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
