import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan2num_kernel(X, Out, C, H, W, BLOCK_W: tl.constexpr):
    # grid = (B*H, num_width_blocks); each program owns one (b,h) row of the
    # width axis and computes the channel-sum (dim=1, keepdim) for that row.
    row = tl.program_id(0)
    b = row // H
    h = row % H

    offs = tl.arange(0, BLOCK_W)
    base = b * C * H * W + h * W
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for cc in range(C):
        acc += tl.load(X + base + cc * H * W + offs, mask=offs < W, other=0.0)

    # nan_to_num on the summed value: nan -> 0, +inf -> +fmax, -inf -> -fmax.
    # Mirrors the reference's torch.sum + nan_to_num (a NaN channel sum -> 0).
    fmax = 3.4028234663852886e38
    finite = acc * acc != fmax
    acc = tl.where((acc > 0) & (finite == 0), fmax, acc)
    acc = tl.where((acc < 0) & (finite == 0), -fmax, acc)
    acc = tl.where(acc != acc, 0.0, acc)

    # keepdim output shape (B,1,H,W): channel dim squeezed, so (b,h,w) row
    tl.store(Out + b * H * W + h * W + offs, acc, mask=offs < W)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty(B, 1, H, W, device=x.device, dtype=x.dtype)
        BLOCK_W = 1
        while BLOCK_W < W:
            BLOCK_W *= 2
        _sum_nan2num_kernel[(B * H, triton.cdiv(W, BLOCK_W))](
            x, out, C, H, W, BLOCK_W=BLOCK_W,
        )
        return out
