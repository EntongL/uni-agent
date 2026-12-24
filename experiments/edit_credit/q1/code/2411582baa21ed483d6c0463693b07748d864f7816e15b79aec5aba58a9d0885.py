import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_flip_2d_kernel(X, Y, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # output block origin in output coordinate space
    om = pid_m * BLOCK_M
    on = pid_n * BLOCK_N

    offs_om = om + tl.arange(0, BLOCK_M)
    offs_on = on + tl.arange(0, BLOCK_N)

    # source indices are flipped: src_m = M-1-om, src_n = N-1-on
    src_m = (M - 1) - offs_om
    src_n = (N - 1) - offs_on

    x_ptrs = X + src_m[:, None] * N + src_n[None, :]
    mask = (offs_om[:, None] < M) & (offs_on[None, :] < N)

    vals = tl.load(x_ptrs, mask=mask)
    vals = tl.floor(vals)

    y_ptrs = Y + offs_om[:, None] * N + offs_on[None, :]
    tl.store(y_ptrs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        y = torch.empty_like(x)

        BLOCK_M = 16
        BLOCK_N = 16

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _floor_flip_2d_kernel[grid](x, y, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return y
