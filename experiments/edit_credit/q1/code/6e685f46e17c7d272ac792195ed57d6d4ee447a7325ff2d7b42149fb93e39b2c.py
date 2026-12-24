import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(x_ptr, y_ptr, out_ptr,
                             N, M,
                             BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    # Reference: gx, gy = torch.meshgrid(x, y)  (default indexing='xy')
    #   gx, gy both have shape (len(x), len(y)) = (N, M)
    #   out = sigmoid(gx + gy), out[i, j] = sigmoid(x[i] + y[j])
    # Each program owns a (BLOCK_N x BLOCK_M) tile of the (N x M) result.
    pid_n = tl.program_id(0)   # over rows (x index, N)
    pid_m = tl.program_id(1)   # over cols (y index, M)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    mask_n = offs_n < N
    mask_m = offs_m < M
    mask = mask_n[:, None] & mask_m[None, :]

    xv = tl.load(x_ptr + offs_n, mask=mask_n, other=0.0)   # (BLOCK_N,) x[i]
    yv = tl.load(y_ptr + offs_m, mask=mask_m, other=0.0)   # (BLOCK_M,) y[j]

    # out[i, j] = sigmoid(x[i] + y[j])
    combined = xv[:, None] + yv[None, :]
    res = tl.sigmoid(combined)

    optr = out_ptr + offs_n[:, None] * M + offs_m[None, :]
    tl.store(optr, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        N = x.shape[0]   # rows
        M = y.shape[0]   # cols
        out = torch.empty((N, M), dtype=x.dtype, device=x.device)
        BLOCK_N = 32
        BLOCK_M = 64
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(M, BLOCK_M))
        _meshgrid_sigmoid_kernel[grid](x, y, out, N, M,
                                       BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)
        return out
