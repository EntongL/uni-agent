import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_kernel(X, Y, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # X, Y contiguous 2D views of shape [M, N]; M = B*C*H (flattened leading
    # dims), N = W (last dim).  Apply, per (b, c) plane over the last two dims
    # [H, W], relu followed by a lower-triangular mask at diagonal 0:
    #   out[m, n] = relu(x[m, n]) if m >= n else 0.0
    #            = x[m, n] if (m >= n and x[m, n] > 0) else 0.0
    offs_m = tl.program_id(0) * BM + tl.arange(0, BM)
    offs_n = tl.program_id(1) * BN + tl.arange(0, BN)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    val = tl.maximum(x, 0.0)
    tril_mask = offs_m[:, None] >= offs_n[None, :]
    val = tl.where(tril_mask, val, 0.0)
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], val, mask=mask)


def _relu_tril(x: torch.Tensor) -> torch.Tensor:
    B, C, H, W = x.shape
    M = B * C * H
    N = W
    x2d = x.reshape(-1, N)
    y2d = torch.empty_like(x2d)
    BM = 32
    BN = 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _relu_tril_kernel[grid](x2d, y2d, M, N, BM=BM, BN=BN)
    return y2d.reshape(x.shape)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _relu_tril(x)
