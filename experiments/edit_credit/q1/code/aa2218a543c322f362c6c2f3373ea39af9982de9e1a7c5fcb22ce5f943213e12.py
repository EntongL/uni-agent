import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(X, OUT, N, M, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_SIZE)
    col_mask = col < M
    val = tl.load(X + row * M + col, mask=col_mask, other=0.0)
    val = tl.maximum(val, 0.0)
    out_row = row * 2
    tl.store(OUT + out_row * M + col, val, mask=col_mask)
    tl.store(OUT + (out_row + 1) * M + col, val, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        M = x.shape[1]
        out = torch.empty((N * 2, M), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(M)
        _relu_repeat_interleave_kernel[(N,)](x, out, N, M, BLOCK_SIZE=BLOCK_SIZE)
        return out
