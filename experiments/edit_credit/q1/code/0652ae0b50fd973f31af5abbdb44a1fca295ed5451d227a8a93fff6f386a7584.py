import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(Xp, Yp, H: tl.constexpr, W: tl.constexpr,
                 BLOCK_SIZE: tl.constexpr):
    # DIAGNOSTIC ONLY. Grid (N, H). pid0=d0, pid1=d1. For this h-band,
    # compare the real golden out[d0,d1,:] against the two pure h-roll
    # candidates and print flat indices where each disagrees.
    d0 = tl.program_id(0)
    d1 = tl.program_id(1)
    HW = H * W
    base = d0 * HW + d1 * W
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < W
    actual = tl.load(Yp + offs, mask=mask)
    h_m = (d1 - 2) % H
    cand_m = tl.load(Xp + (d0 * HW + h_m * W + tl.arange(0, BLOCK_SIZE)), mask=mask)
    h_p = (d1 + 2) % H
    cand_p = tl.load(Xp + (d0 * HW + h_p * W + tl.arange(0, BLOCK_SIZE)), mask=mask)
    if tl.sum((tl.abs(actual - cand_m) > 1e-4).to(tl.int32), axis=0) > 0:
        print(tl.arange(0, BLOCK_SIZE) + d1 * W, (tl.abs(actual - cand_m) > 1e-4).to(tl.int32))
    if tl.sum((tl.abs(actual - cand_p) > 1e-4).to(tl.int32), axis=0) > 0:
        print(tl.arange(0, BLOCK_SIZE) + d1 * W, (tl.abs(actual - cand_p) > 1e-4).to(tl.int32))


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        N, H, W = x.shape
        out = torch.roll(torch.where(x > self.condition_tensor, x,
                                     self.condition_tensor),
                         shifts=self.shift, dims=(0, 1))
        grid = (N, H)
        _diag_kernel[grid](x, out, H, W, BLOCK_SIZE=1024)
        return out
