import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(X, OUT, M, N, k, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x = tl.load(x_ptrs, mask=mask, other=0.0)

    # triu keeps element where col - row >= k  =>  (n - m) >= k
    keep = (offs_n[None, :] - offs_m[:, None]) >= k

    x = tl.where(keep & mask, x, 0.0)

    # remainder(x, 3): (x - floor(x/3)*3)
    out = x - tl.floor(x / 3.0) * 3.0

    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)

        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_remainder_kernel[grid](x, out, M, N, self.diagonal,
                                     BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
