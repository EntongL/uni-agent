import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll2d_kernel(X, Y, N, H, W, S0, S1, BLOCK_SIZE: tl.constexpr):
    # torch.roll(x, shifts=(S0,S1), dims=(0,1)):  out[i,j,k] = x[(i-S0)%N, (j-S1)%H, k].
    # Elementwise gather over flat-contiguous memory; no in-place writes, no
    # aliasing.  Output is a freshly-allocated contiguous tensor returned as a
    # plain torch.Tensor (the Triton kernel fills it).
    pid_n = tl.program_id(0)
    pid_hw = tl.program_id(1)
    offs = pid_hw * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    j0 = offs // W
    k0 = offs - j0 * W
    j1 = (j0 - S1) % H
    n1 = (pid_n - S0) % N

    mask = offs < (H * W)
    x_ptrs = X + n1 * (H * W) + j1 * W + k0
    y_ptrs = Y + pid_n * (H * W) + offs
    tl.store(y_ptrs, tl.load(x_ptrs, mask=mask), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        N, H, W = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (N, triton.cdiv(H * W, BLOCK_SIZE))
        _roll2d_kernel[grid](
            x, y, N, H, W,
            self.shift[0], self.shift[1],
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
