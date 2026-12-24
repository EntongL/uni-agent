import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused split -> per-chunk clamp -> cat along dim=input_size.
# Splitting a tensor along a contiguous inner dimension and concatenating the
# chunks back along the same dimension is the identity permutation of memory,
# so the whole op reduces to a contiguous elementwise clamp that preserves
# both the values and the exact output shape.
@triton.jit
def _clamp_kernel(X, Y, MINV, MAXV, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    for off in tl.range(0, X.numel(), BLOCK_SIZE * tl.num_programs(0)):
        idx = base + off + tl.arange(0, BLOCK_SIZE)
        v = tl.load(X + idx)
        v = tl.maximum(tl.minimum(v, MAXV), MINV)
        tl.store(Y + idx, v)


class ModelNew(nn.Module):
    def __init__(self, input_size, split_size, num_splits, min_value, max_value):
        super().__init__()
        self.input_size = input_size
        self.split_size = split_size
        self.num_splits = num_splits
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        minv = float(self.min_value)
        maxv = float(self.max_value)

        xc = x if x.is_contiguous() else x.contiguous()
        out = torch.empty_like(xc)
        n = xc.numel()
        BLOCK_SIZE = 1024
        nprog = 256
        _clamp_kernel[(nprog,)](xc, out, minv, maxv, BLOCK_SIZE=BLOCK_SIZE)
        return out
