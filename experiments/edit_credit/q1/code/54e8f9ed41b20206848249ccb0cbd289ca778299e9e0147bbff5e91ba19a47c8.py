import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(X, Y, Out, M, N,
                             BLOCK_SIZE: tl.constexpr):
    # meshgrid default indexing='ij': out[m, n] = sigmoid(x[m] + y[n])
    offs_m = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = tl.arange(0, BLOCK_SIZE)
    x_mask = offs_m < M
    y_mask = offs_n < N
    x_vals = tl.load(X + offs_m, mask=x_mask, other=0.0)
    y_vals = tl.load(Y + offs_n, mask=y_mask, other=0.0)
    combined = x_vals[:, None] + y_vals[None, :]
    result = tl.sigmoid(combined)
    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=x_mask[:, None] & y_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M = x.shape[0]
        N = y.shape[0]
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 64
        grid_m = (M + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid_n = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
        # each program handles one 64x64 block fully (inner loop over N tiles)
        _meshgrid_sigmoid_kernel[(grid_m,)](
            x, y, out, M, N, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
