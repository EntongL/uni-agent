import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cat_kernel(X, Y, min_val, max_val, N, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    m = offs < N
    v = tl.load(X + offs, mask=m, other=0.0)
    v = tl.minimum(tl.maximum(v, min_val), max_val)
    tl.store(Y + offs, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_size, split_size, num_splits, min_value, max_value):
        super().__init__()
        self.input_size = input_size
        self.split_size = split_size
        self.num_splits = num_splits
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLK = 256
        _clamp_cat_kernel[(triton.cdiv(N, BLK),)](
            x, y, self.min_value, self.max_value, N, BLK=BLK
        )
        return y
