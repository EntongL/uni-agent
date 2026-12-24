import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, M, N, K, s0, s1, BLOCK_SIZE: tl.constexpr):
    # X and Y are flattened 1D tensors of shape [M, N, K].
    # torch.roll(x, shifts=(s0, s1), dims=(0, 1)):
    #   out[a,b,c] = x[(a-s0)%M, (b-s1)%N, c]
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = M * N * K
    mask = offs < total
    c = offs % K
    nb = offs // K
    b = nb % N
    a = nb // N
    a_src = (a - s0) % M
    b_src = (b - s1) % N
    src = ((a_src * N + b_src) * K + c)
    x = tl.load(X + src, mask=mask)
    tl.store(Y + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        y = torch.empty_like(x)
        M, N, K = x.shape
        total = M * N * K
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll_kernel[grid](
            x, y, M, N, K,
            int(self.shift[0]), int(self.shift[1]),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
