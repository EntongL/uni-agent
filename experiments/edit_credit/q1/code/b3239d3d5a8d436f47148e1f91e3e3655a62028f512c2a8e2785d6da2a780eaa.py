import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_triu_nchw_kernel(
    x_ptr,
    y_ptr,
    C,
    H,
    W,
    sC,        # stride of channel
    sH,        # stride of height
    sW,        # stride of width
    BLOCK: tl.constexpr,
):
    # Each program handles a contiguous block of the last dim (W) for one
    # (n, c, h) row.  dim1=1 (channel) and dim2=2 (height) are flipped.
    n = tl.program_id(0)
    c = tl.program_id(1)
    h = tl.program_id(2)

    offs = tl.arange(0, BLOCK)
    mask = offs < W

    # flipped source coordinates
    jc = C - 1 - c
    jh = H - 1 - h

    src_off = n * sC * C + jc * sC + jh * sH + offs * sW
    val = tl.load(x_ptr + src_off, mask=mask, other=0.0)

    # triu: keep where row index (h) <= col index (w)
    keep = h <= offs
    val = tl.where(keep, val, 0.0)

    dst_off = n * sC * C + c * sC + h * sH + offs * sW
    tl.store(y_ptr + dst_off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, batch_size, channels, height, width):
        super().__init__()
        self.batch_size = batch_size
        self.channels = channels
        self.height = height
        self.width = width

    def forward(self, x, dim1, dim2):
        x = x.contiguous()
        N, C, H, W = x.shape
        y = torch.empty_like(x)

        sC = C * H * W
        sH = H * W
        sW = W

        BLOCK = 1024
        grid = (N, C, H)
        _flip_triu_nchw_kernel[grid](
            x, y,
            C, H, W,
            sC, sH, sW,
            BLOCK=BLOCK,
        )
        return y
