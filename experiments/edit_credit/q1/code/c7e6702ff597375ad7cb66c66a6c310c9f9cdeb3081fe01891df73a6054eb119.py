import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_sigmoid_kernel(X, OUT, B, H, W, BLOCK_SIZE: tl.constexpr):
    """Flip along dim 0 then apply sigmoid.
    Input shape: (B, H, W), contiguous.
    Output[b, h, w] = sigmoid(x[B-1-b, h, w])
    Each program handles one (b, h) row of W elements, tiling over W.
    """
    pid_bh = tl.program_id(0)
    b = pid_bh // H
    h = pid_bh % H

    # flipped source batch index
    src_b = B - 1 - b

    # row offset in source: src_b * H * W + h * W
    src_base = src_b * H * W + h * W
    dst_base = b * H * W + h * W

    for w_start in tl.range(0, W, BLOCK_SIZE):
        w_offsets = w_start + tl.arange(0, BLOCK_SIZE)
        mask = w_offsets < W
        vals = tl.load(X + src_base + w_offsets, mask=mask)
        # sigmoid
        sig = tl.sigmoid(vals)
        tl.store(OUT + dst_base + w_offsets, sig, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)

        # one program per (b, h) row
        grid = (B * H,)
        BLOCK_SIZE = triton.next_power_of_2(W)

        _flip_sigmoid_kernel[grid](x, out, B, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
