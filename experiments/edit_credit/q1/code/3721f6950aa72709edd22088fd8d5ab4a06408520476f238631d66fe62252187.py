import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)
    col = tl.program_id(1)
    x = tl.load(X + r * N + col)
    y = tl.maximum(x, 0.0)
    tl.store(Y + (2 * r) * N + col, y)
    tl.store(Y + (2 * r + 1) * N + col, y)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        R = x.shape[0]
        N = x.shape[1]
        out = torch.empty((2 * R, N), dtype=x.dtype, device=x.device)
        _relu_repeat_interleave_kernel[(R, N)](x, out, N, BLOCK_SIZE=1)
        return out
