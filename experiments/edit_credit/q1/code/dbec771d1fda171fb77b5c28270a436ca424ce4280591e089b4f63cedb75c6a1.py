import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(X, Y, B, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    xptr = X + b * M * N + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    x = tl.load(xptr, mask=mask, other=0.0)

    # keep lower triangle (i >= j), else 0
    tril = tl.where(offs_m[:, None] >= offs_n[None, :], x, 0.0)

    # sign
    s = tl.where(tril > 0, 1.0, tl.where(tril < 0, -1.0, 0.0))

    yptr = Y + b * M * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(yptr, s, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        B, M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), B)
        _tril_sign_kernel[grid](x, y, B, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return y
