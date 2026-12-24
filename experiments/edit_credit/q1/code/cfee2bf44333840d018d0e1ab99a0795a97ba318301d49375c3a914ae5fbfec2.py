import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_expm1_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col_off = tl.program_id(1) * BLOCK_SIZE
    col_idx = col_off + tl.arange(0, BLOCK_SIZE)
    mask = col_idx < N
    offs = row * N + col_idx
    x = tl.load(X + offs, mask=mask)
    xr = tl.maximum(x, 0.0)
    y = tl.exp(xr) - 1.0
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.numel() // M
        y = torch.empty_like(x)
        BLOCK_SIZE = 32
        grid = (M, triton.cdiv(N, BLOCK_SIZE))
        _relu_expm1_kernel[grid](x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
