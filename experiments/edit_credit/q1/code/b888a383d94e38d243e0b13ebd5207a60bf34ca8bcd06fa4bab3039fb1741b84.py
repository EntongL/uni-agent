import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_split_cat_kernel(X, Y, MINV, MAXV, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.minimum(tl.maximum(x, MINV), MAXV)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, split_size, num_splits, min_value, max_value):
        super().__init__()
        self.input_size = input_size
        self.split_size = split_size
        self.num_splits = num_splits
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        minv = float(self.min_value)
        maxv = float(self.max_value)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _clamp_split_cat_kernel[grid](x, out, minv, maxv, N,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return out
