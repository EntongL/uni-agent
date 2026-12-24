import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_kernel(X, Y,
                      M, N,  # M = B*C, N = H (also W, square last two dims)
                      BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    row_idx = offs_m % N  # row within last-two-dim matrix (H dim)
    col_idx = offs_n % N  # col within last-two-dim matrix (W dim)

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    mask_m = offs_m[:, None] < M
    mask_n = offs_n[None, :] < N
    load_mask = mask_m & mask_n

    x = tl.load(x_ptrs, mask=load_mask, other=0.0)
    x = tl.maximum(x, 0.0)

    keep = (row_idx[:, None] >= col_idx[None, :]) & load_mask
    x = tl.where(keep, x, 0.0)

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, x, mask=load_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        M = B * C * H
        N = W
        y = torch.empty_like(x)

        BM = 64
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _relu_tril_kernel[grid](x, y, M, N, BM=BM, BN=BN)
        return y
