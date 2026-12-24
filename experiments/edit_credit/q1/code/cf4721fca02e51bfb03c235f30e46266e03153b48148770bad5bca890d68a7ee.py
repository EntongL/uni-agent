import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col0 = tl.program_id(1) * BLOCK_SIZE
    offs = col0 + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(X + row * N + offs, mask=mask, other=0.0)
    vals = tl.maximum(vals, 0.0)
    tl.store(Y + (row * 2) * N + offs, vals, mask=mask)
    tl.store(Y + (row * 2 + 1) * N + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty((M * 2, N), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        grid = (M, triton.cdiv(N, BLOCK_SIZE))
        _relu_repeat_interleave_kernel[grid](x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
