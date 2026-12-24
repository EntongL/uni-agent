import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_clamp_cat_kernel(
    X, Y,
    C, D,
    MIN_VAL, MAX_VAL,
    BLOCK_SIZE: tl.constexpr,
):
    # Single fused elementwise clamp over the contiguous buffer.
    # X and Y are contiguous [C, D] buffers; every element is clamped to
    # [MIN_VAL, MAX_VAL]. One launch, one tl.load, one tl.store.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    N = C * D
    mask = offs < N
    v = tl.load(X + offs, mask=mask)
    v = tl.minimum(v, MAX_VAL)
    v = tl.maximum(v, MIN_VAL)
    tl.store(Y + offs, v, mask=mask)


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
        MIN_VAL = float(self.min_value)
        MAX_VAL = float(self.max_value)
        # shapes and strides only: x is [B, C, H, W], contiguous last dim.
        B = int(x.shape[0])
        C = int(x.shape[1])
        H = int(x.shape[2])
        W = int(x.shape[3])
        N = B * C * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _split_clamp_cat_kernel[grid](x, y, B * C * H, W, MIN_VAL, MAX_VAL, BLOCK_SIZE=BLOCK_SIZE)
        return y
