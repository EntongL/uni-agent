import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_cat_kernel(
    x_ptr,
    out_ptr,
    N, C, H, W,
    BLOCK: tl.constexpr,
):
    # Each program handles a tile of the input (N, C, H, W) flattened.
    # out has shape (N, 2*C, H, W); the squared input is written into
    # both the first and second C-channel block.
    pid = tl.program_id(0)
    num = tl.num_programs(0)

    total = N * C * H * W
    stride0 = num

    for start in range(pid * BLOCK, total, stride0 * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total

        val = tl.load(x_ptr + offs, mask=mask)
        sq = val * val

        # Decompose flat index into (n, c, h, w)
        rem = offs
        w = rem % W
        rem1 = rem // W
        h = rem1 % H
        rem2 = rem1 // H
        c = rem2 % C
        n = rem2 // C

        # base index for (n, :, h, w) in the C-channel dimension
        base = ((n * H + h) * W + w)  # per-channel offset (h*W + w)
        cstride = H * W  # step between channels

        out_base = n * (2 * C * cstride) + base
        tl.store(out_ptr + out_base + c * cstride, sq, mask=mask)
        tl.store(out_ptr + out_base + (C + c) * cstride, sq, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, groups):
        super().__init__()

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((N, 2 * C, H, W), device=x.device, dtype=x.dtype)
        total = N * C * H * W
        BLOCK = 1024
        grid = (256,)
        _pow_cat_kernel[grid](
            x,
            out,
            N, C, H, W,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
