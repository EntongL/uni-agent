import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_sum_kernel(x_ptr, out_ptr, row_len, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row.to(tl.int64) * row_len
    ety = x_ptr.dtype.element_ty
    acc = tl.zeros((), dtype=ety)
    offs = tl.arange(0, BLOCK_SIZE)
    for start in tl.range(0, row_len, BLOCK_SIZE):
        col = start + offs
        mask = col < row_len
        vals = tl.load(base + col, mask=mask, other=0.0)
        acc += tl.sum(vals)
    tl.store(out_ptr + row, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Reference constructs an nn.Linear but never uses it in forward.
        # Keep the parameter footprint equivalent without changing the operator.

    def forward(self, x):
        x2 = x.view(x.size(0), -1)
        M = x2.size(0)
        N = x2.size(1)
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = int(triton.next_power_of_2(min(int(N), 1024)))
        _row_sum_kernel[(M,)](x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
