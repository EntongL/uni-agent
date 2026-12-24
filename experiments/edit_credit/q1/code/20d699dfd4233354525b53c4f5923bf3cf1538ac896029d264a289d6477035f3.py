import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_logical_or_transpose_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    # X is (M, N). out[i,j] = relu(X[i,j]) != 0 OR relu(X[j,i]) != 0
    # X[i,j] at row i col j; X[j,i] is transpose at [i,j] = X[i,j] of transposed = X[j, i]
    # load X[i, j]
    x_ij = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=0.0)
    # load X[j, i] i.e. X transposed: element at [i, j] of X^T is X[j, i]
    # X[j, i] address = j * N + i = offs_n * N + offs_m
    x_ji = tl.load(X + offs_n[:, None] * N + offs_m[None, :], mask=mask2d, other=0.0)

    relu_ij = tl.where(x_ij > 0, 1.0, 0.0)
    relu_ji = tl.where(x_ji > 0, 1.0, 0.0)

    # logical_or on floats: (a != 0) | (b != 0)
    result = (relu_ij != 0) | (relu_ji != 0)

    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], result, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        out = torch.empty((M, N), device=x.device, dtype=torch.bool)
        BLOCK_SIZE = 64
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        _relu_logical_or_transpose_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
