import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll2d_kernel(X, Y, M, N, s0, s1, BLOCK_SIZE: tl.constexpr):
    # 2D cyclic roll: out[i, j] = in[(i - s0) % M, (j - s1) % N]
    # (matches torch.roll(x, shifts=(s0, s1), dims=(0, 1)) over a (M, N) view)
    row = tl.program_id(0)
    src_row = (row - s0) % M
    cols = tl.arange(0, BLOCK_SIZE)
    col_mask = cols < N
    src_col = (cols - s1) % N
    src_off = src_row * N + src_col
    val = tl.load(X + src_off, mask=col_mask)
    tl.store(Y + row * N + cols, val, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        x = self.identity(x)
        B, H, W = x.shape
        M = B * H
        N = W
        y = torch.empty_like(x)
        s0 = self.shift[0]
        s1 = self.shift[1]
        X = x.view(M, N)
        Y = y.view(M, N)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _roll2d_kernel[(M,)](X, Y, M, N, s0, s1, BLOCK_SIZE=BLOCK_SIZE)
        return y
