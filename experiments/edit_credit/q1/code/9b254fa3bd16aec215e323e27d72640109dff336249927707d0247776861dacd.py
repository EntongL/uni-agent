import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_rot90_kernel(X, Y, B, N, M, threshold, BLOCK_B: tl.constexpr, BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)

    i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    # rot90 k=1 CCW on dims (1,2): out[b,i,j] = x[b, N-1-j, i]
    src_k = N - 1 - j
    src_i = i

    x_ptrs = X + pid_b * N * M + src_k[None, :] * M + src_i[:, None]
    m = (i[:, None] < N) & (j[None, :] < M)
    x = tl.load(x_ptrs, mask=m, other=0.0)
    val = x > threshold

    y_ptrs = Y + pid_b * N * M + i[:, None] * M + j[None, :]
    tl.store(y_ptrs, val, mask=m)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        x = self.tensor
        B, N, M = x.shape[0], x.shape[1], x.shape[2]
        out = torch.empty_like(x, dtype=torch.bool)
        BLOCK_I = 16
        BLOCK_J = 16
        grid = (B, triton.cdiv(N, BLOCK_I), triton.cdiv(M, BLOCK_J))
        _gt_rot90_kernel[grid](x, out, B, N, M, threshold,
                               BLOCK_B=1, BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out
