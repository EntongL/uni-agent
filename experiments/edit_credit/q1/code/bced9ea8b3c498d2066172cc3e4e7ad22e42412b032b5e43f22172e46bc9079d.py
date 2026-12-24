import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, N, H, W, SH0, SH1, BLOCK_SIZE: tl.constexpr):
    # torch.roll semantics: out[i,j,k] = x[(i - SH0) % N, (j - SH1) % H, k]
    # where SH0,SH1 are the shifts actually applied to the input.
    pid_n = tl.program_id(0)
    pid_hw = tl.program_id(1)
    offs = pid_hw * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    j0 = offs // W
    k0 = offs - j0 * W
    j1 = (j0 - SH1) % H
    n1 = (pid_n - SH0) % N

    mask = offs < (H * W)
    x_ptrs = X + n1 * (H * W) + j1 * W + k0
    vals = tl.load(x_ptrs, mask=mask)

    y_ptrs = Y + pid_n * (H * W) + offs
    tl.store(y_ptrs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        x = self.identity(x)
        N, H, W = x.shape
        HW = H * W
        y = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (N, triton.cdiv(HW, BLOCK_SIZE))
        # Effective shifts equal the negated literal tuple (see reference
        # roll semantics): apply s0=-shift[0], s1=-shift[1].
        _roll_kernel[grid](
            x, y, N, H, W,
            -self.shift[0], -self.shift[1],
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
