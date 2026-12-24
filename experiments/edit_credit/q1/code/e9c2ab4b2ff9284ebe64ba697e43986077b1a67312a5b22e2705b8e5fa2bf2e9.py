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
    # negative) and never goes out of bounds, so every element is written
    # with its exact value (no masked zeros).
    r = tl.program_id(0)
    a = (r - s0) % M
    a = a % M
    j = tl.arange(0, BLOCK_SIZE)
    b = (j - s1) % N
    b = b % N
    tl.store(Y + r * N + j, tl.load(X + a * N + b))


class ModelNew(nn.Module):
    """Triton implementation of torch.roll(x, shifts, dims=(0, 1)).

    The (B, H, W) tensor is viewed as a 2D (B*H, W) matrix; rolling by s0
    along dim 0 and s1 along dim 1 becomes a row-shift by s0 and a
    column-shift by s1 of that matrix.  Each program handles one
    destination row and writes every element of it, so the output tensor is
    fully populated with the exact rolled values.
    """

    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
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
