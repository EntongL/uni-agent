import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_triu_kernel(
    x_ptr,
    out_ptr,
    batch_size,
    channels,
    height,
    width,
    dim1,
    dim2,
    BLOCK: tl.constexpr,
):
    total = batch_size * channels * height * width
    nprog = tl.num_programs(0)
    pid0 = tl.program_id(0)

    for start in range(pid0 * BLOCK, total, nprog * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total

        # Unravel flat index into (b, c, h, w).
        w = idx % width
        idx1 = idx // width
        h = idx1 % height
        idx2 = idx1 // height
        c = idx2 % channels
        b = idx2 // channels

        # Flip dims dim1 (channel) and dim2 (height) of the *source*.
        # out[b, c, h, w] = x[b, channels-1-c, height-1-h, w]
        src_c = c
        src_h = h
        if dim1 == 1:
            src_c = channels - 1 - c
        if dim2 == 2:
            src_h = height - 1 - h

        src_flat = ((b * channels + src_c) * height + src_h) * width + w
        val = tl.load(x_ptr + src_flat, mask=mask, other=0.0)

        # torch.triu on a 4-D tensor operates on the last two dims (h, w) and
        # keeps elements on/above the diagonal, i.e. where col >= row (w >= h).
        keep = w >= h
        val = tl.where(keep, val, 0.0)

        tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, batch_size, channels, height, width):
        super().__init__()
        self.batch_size = batch_size
        self.channels = channels
        self.height = height
        self.width = width

    def forward(self, x, dim1, dim2):
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (256,)
        _flip_triu_kernel[grid](
            x,
            out,
            self.batch_size,
            self.channels,
            self.height,
            self.width,
            dim1,
            dim2,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
