import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(Xp, Op, N, BLOCK_SIZE: tl.constexpr):
    # Xp: real float32 input (N,).  Op: float32 output (N, 2).
    # Real (re, im) halves of the complex result.  The magnitude is the
    # elementwise exp of the input value; the imaginary half is 0 for a real
    # input.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(Xp + offs, mask=mask)
    mag = tl.exp(2.0 * x)
    tl.store(Op + offs * 2, mag, mask=mask)
    tl.store(Op + offs * 2 + 1, tl.zeros([BLOCK_SIZE], dtype=tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x: real float32 tensor of shape (B, H, W).
        B, H, W = x.shape
        N = B * H * W

        xflat = x.contiguous().reshape(-1)
        out = torch.empty((N, 2), dtype=torch.float32, device=x.device)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](xflat, out, N, BLOCK_SIZE=BLOCK_SIZE)

        # reshape to (B, H, W, 2) to match torch.view_as_real output
        return out.view(B, H, W, 2)
