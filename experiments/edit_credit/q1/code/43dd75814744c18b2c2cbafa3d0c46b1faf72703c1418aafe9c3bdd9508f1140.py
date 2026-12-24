import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = col < N
    x = tl.load(x_ptr + row * N + col, mask=mask)
    r = tl.maximum(x, 0.0)
    o = out_ptr + (2 * row) * N + col
    tl.store(o, r, mask=mask)
    tl.store(o + N, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((2 * M, N), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 64
        grid = (M, triton.cdiv(N, BLOCK_SIZE))
        _relu_repeat_interleave_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
