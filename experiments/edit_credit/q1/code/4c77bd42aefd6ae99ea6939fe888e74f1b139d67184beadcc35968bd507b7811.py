import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_normalize_kernel(X, Out, Batch, HW, BLOCK_B: tl.constexpr, BLOCK_HW: tl.constexpr):
    # X: (Batch, 1, H, W) contiguous -> view as (Batch, HW)
    # out[b, hw] = x[b, hw] / norm[hw]
    # norm[hw] = sqrt(sum_b x[b, hw]^2)
    # Grid: (HW // BLOCK_HW,)
    pid = tl.program_id(0)
    hw_offs = pid * BLOCK_HW + tl.arange(0, BLOCK_HW)
    hw_mask = hw_offs < HW
    b_offs = tl.arange(0, BLOCK_B)
    b_mask = b_offs < Batch
    mask = b_mask[:, None] & hw_mask[None, :]
    x = tl.load(X + b_offs[:, None] * HW + hw_offs[None, :], mask=mask, other=0.0)
    sq = tl.sum(x * x, axis=0)
    norm = tl.sqrt(sq)
    out = x / norm[None, :]
    tl.store(Out + b_offs[:, None] * HW + hw_offs[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x shape: (batch, 1, height, width)
        # squeeze dim 1 -> (batch, height, width)
        # normalize along dim 0 (batch)
        shape = x.shape
        batch = shape[0]
        height = shape[2]
        width = shape[3]
        hw = height * width
        out = torch.empty((batch, height, width), dtype=x.dtype, device=x.device)
        BLOCK_B = 32
        BLOCK_HW = 32
        grid = (hw // BLOCK_HW,)
        _squeeze_normalize_kernel[grid](
            x, out, batch, hw,
            BLOCK_B=BLOCK_B, BLOCK_HW=BLOCK_HW,
        )
        return out
