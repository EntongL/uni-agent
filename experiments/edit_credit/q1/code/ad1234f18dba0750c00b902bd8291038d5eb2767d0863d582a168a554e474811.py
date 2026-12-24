import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_transpose_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    # X is (M, N); load tile X[m, n]
    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask)

    # log1p(x) = log(x + 1)
    y = tl.log(x + 1.0)

    # Y is (N, M); store Y[n, m] = y[m, n]
    y_ptrs = Y + offs_n[:, None] * M + offs_m[None, :]
    tl.store(y_ptrs, tl.trans(y), mask=mask_n[:, None] & mask_m[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty((N, M), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 16
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        _log1p_transpose_kernel[grid](x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
