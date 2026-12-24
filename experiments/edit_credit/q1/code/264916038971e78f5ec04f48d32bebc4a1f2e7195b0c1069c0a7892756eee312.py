import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, M, N, shift_m, shift_n, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # wrap-around source indices for the 2D roll
    src_m = (offs_m - shift_m) % M
    src_n = (offs_n - shift_n) % N

    x = tl.load(X + src_m * N + src_n)
    tl.store(Y + offs_m * N + offs_n, x)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        shift = self.shift
        if isinstance(shift, (list, tuple)):
            sm, sn = int(shift[0]), int(shift[1])
        else:
            sm, sn = int(shift), 0

        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)

        BLOCK_SIZE = 64
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        _roll_kernel[grid](x, out, M, N, sm, sn, BLOCK_SIZE=BLOCK_SIZE)
        return out
