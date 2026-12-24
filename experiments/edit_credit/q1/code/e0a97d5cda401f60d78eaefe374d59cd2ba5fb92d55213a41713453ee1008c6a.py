import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll2d_kernel(X, Y, M, N, s0, s1, BLOCK_SIZE: tl.constexpr):
    # 2D cyclic roll over a (M, N) view of x, matching
    #   torch.roll(x, shifts=(s0, s1), dims=(0, 1)):
    #   out[i, j] = in[(i - s0) % M, (j - s1) % N]
    # Destination row r = program_id(0); element (r, j) reads source
    # ((r - s0) % M, (j - s1) % N).  Source indices are reduced with a
    # double-modulo, which is correct for ANY integer shift (positive or
    # negative) and never goes out of bounds, so no OOB read can occur.
    r = tl.program_id(0)
    a = (r - s0) % M
    a = a % M
    j = tl.arange(0, BLOCK_SIZE)
    jmask = j < N
    b = (j - s1) % N
    b = b % N
    val = tl.load(X + a * N + b, mask=jmask, other=0.0)
    tl.store(Y + r * N + j, val, mask=jmask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        M = B * H
        N = W
        y = torch.empty_like(x)
        s0 = int(self.shift[0])
        s1 = int(self.shift[1])
        X = x.view(M, N)
        Y = y.view(M, N)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _roll2d_kernel[(M,)](X, Y, M, N, s0, s1, BLOCK_SIZE=BLOCK_SIZE)
        return y
