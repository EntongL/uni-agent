import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_amax_kernel(x_ptr, out_ptr, batch, channels, height, width,
                     BLOCK_W: tl.constexpr):
    # x shape: (batch, channels, height, width)
    # GLU along dim=-1 (width): split width into two halves
    # result[b, c, h] = amax over w_half of (x[b,c,h,w] * sigmoid(x[b,c,h,w+width//2]))
    # Output shape: (batch, height, width//2) after amax over channels
    # Wait: GLU splits last dim, giving (batch, channels, height, width//2)
    # then amax(dim=1) gives (batch, height, width//2)

    bh = tl.program_id(0)  # batch * height index
    w_id = tl.program_id(1)  # width-half tile index

    b = bh // height
    h = bh % height

    half_w = width // 2
    w_start = w_id * BLOCK_W
    w_end = tl.minimum(w_start + BLOCK_W, half_w)

    # For each w position in [w_start, w_end), compute:
    #   max over c in [0, channels) of x[b, c, h, w] * sigmoid(x[b, c, h, w + half_w])
    w_offsets = w_start + tl.arange(0, BLOCK_W)
    w_mask = w_offsets < half_w

    result = tl.full([BLOCK_W], float('-inf'), dtype=tl.float32)

    # x index: ((b * channels + c) * height + h) * width + w
    base = (b * channels * height + h) * width
    for c in range(0, channels):
        idx1 = base + c * height * width + w_offsets
        idx2 = base + c * height * width + half_w + w_offsets
        a = tl.load(x_ptr + idx1, mask=w_mask, other=0.0)
        bval = tl.load(x_ptr + idx2, mask=w_mask, other=0.0)
        glu_val = a * tl.sigmoid(bval)
        result = tl.maximum(result, glu_val)

    # output shape: (batch, height, half_w)
    # out index: (b * height + h) * half_w + w
    out_idx = (b * height + h) * half_w + w_offsets
    tl.store(out_ptr + out_idx, result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        batch, channels, height, width = x.shape
        half_w = width // 2
        out = torch.empty(batch, height, half_w, device=x.device, dtype=x.dtype)

        BLOCK_W = 128
        grid_w = (half_w + BLOCK_W - 1) // BLOCK_W
        grid = (batch * height, grid_w)

        _glu_amax_kernel[grid](
            x, out, batch, channels, height, width,
            BLOCK_W=BLOCK_W,
        )
        return out
