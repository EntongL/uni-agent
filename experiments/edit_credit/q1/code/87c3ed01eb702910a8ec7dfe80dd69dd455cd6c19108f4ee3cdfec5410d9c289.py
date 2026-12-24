import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel_hb(X, Y, N, H, W, SH0, SH1, BLOCK_SIZE: tl.constexpr):
    # torch.roll(x, shifts=(SH0,SH1), dims=(0,1)):
    #   out[i,j,k] = x[(i - SH0) % N, (j - SH1) % H, k]
    # Grid is (H, N) -- height-first (deliberately different axis order from
    # the batch-first layout) to diagnose whether failures are a flat-index /
    # memory-order artifact or a true value mismatch.
    pid_h = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs = pid_h * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    k = offs % W

    n1 = (pid_n - SH0) % N
    j1 = (pid_h - SH1) % H

    x_ptrs = X + n1 * (H * W) + j1 * W + k
    y_ptrs = Y + pid_n * (H * W) + pid_h * W + k
    tl.store(y_ptrs, tl.load(x_ptrs))


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        x = self.identity(x)
        N, H, W = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = W
        grid = (H, N)
        _roll_kernel_hb[grid](
            x, y, N, H, W,
            self.shift[0], self.shift[1],
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
