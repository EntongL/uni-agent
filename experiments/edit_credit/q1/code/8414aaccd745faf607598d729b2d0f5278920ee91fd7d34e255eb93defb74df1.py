import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(x_ptr, y_ptr, out_ptr,
                             M, N,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    # x has length N (columns), y has length M (rows)
    x = tl.load(x_ptr + offs_n, mask=mask_n, other=0.0)
    y = tl.load(y_ptr + offs_m, mask=mask_m, other=0.0)
    combined = y[:, None] + x[None, :]
    res = tl.sigmoid(combined)
    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        N = x.shape[0]
        M = y.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _meshgrid_sigmoid_kernel[grid](x, y, out, M, N,
                                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
