import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_or_transpose_kernel_2d(
    X_ptr,
    OUT_ptr,
    N,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_i = pid_i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_j = pid_j * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    i = offs_i[:, None]
    j = offs_j[None, :]

    mask = (i < N) & (j < M)

    # relu(X[i, j]); X layout (N, M), offset i*M + j
    a = tl.load(X_ptr + i * M + j, mask=mask, other=0.0)
    ra = tl.maximum(a, 0.0)

    # relu(X[j, i]); X[j, i] offset j*M + i. Guard row j<N and col i<M.
    mt_mask = mask & (j < N) & (i < M)
    b = tl.load(X_ptr + j * M + i, mask=mt_mask, other=0.0)
    rb = tl.maximum(b, 0.0)

    res = (ra > 0.0) | (rb > 0.0)

    tl.store(OUT_ptr + i * M + j, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x):
        N = x.shape[0]
        M = x.shape[1]
        x = x.contiguous()
        out = torch.empty((N, M), device=x.device, dtype=torch.bool)

        BLOCK_SIZE = 128
        grid2 = (triton.cdiv(N, BLOCK_SIZE), triton.cdiv(M, BLOCK_SIZE))
        _relu_or_transpose_kernel_2d[grid2](x, out, N, M, BLOCK_SIZE=BLOCK_SIZE)
        return out
