import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(X, Y, M, N, diagonal,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)

    # torch.triu(x, diagonal=d): keep where col - row >= d  (i.e. row - col <= -d)
    keep = (offs_m[:, None] - offs_n[None, :]) <= (-diagonal)

    x = tl.where(keep, x, 0.0)

    # torch.remainder(x, 3): floored, r = x - floor(x/3)*3, in [0,3)
    r = x - tl.floor(x / 3.0) * 3.0

    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal
        # input_shape is [N, diagonal] per get_init_inputs(); element [0] is N.
        # M is read from x at forward time.
        self.N = input_shape[0]

    def forward(self, x):
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_remainder_kernel[grid](x, y, M, N, self.diagonal,
                                     BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return y
