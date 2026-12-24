import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_logical_not_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    pad_top, pad_bottom, pad_left, pad_right,
    BLOCK: tl.constexpr,
):
    # Output spatial dims
    out_h = H + pad_top + pad_bottom
    out_w = W + pad_left + pad_right
    total = N * C * out_h * out_w

    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    # Decompose linear index into (n, c, oh, ow)
    ow = offs % out_w
    tmp = offs // out_w
    oh = tmp % out_h
    tmp = tmp // out_h
    c = tmp % C
    n = tmp // C

    # Source coordinates
    sh = oh - pad_top
    sw = ow - pad_left

    in_mask = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)
    src_idx = ((n * C + c) * H + sh) * W + sw
    val = tl.load(x_ptr + src_idx, mask=in_mask & mask, other=0.0)

    # logical_not: nonzero -> 0, zero -> 1
    result = tl.where(val != 0, 0.0, 1.0)

    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        pad_top, pad_bottom, pad_left, pad_right = self.padding_size
        N, C, H, W = x.shape
        out_h = H + pad_top + pad_bottom
        out_w = W + pad_left + pad_right
        out = torch.empty((N, C, out_h, out_w), dtype=x.dtype, device=x.device)

        total = N * C * out_h * out_w
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)

        _pad_logical_not_kernel[grid](
            x, out,
            N, C, H, W,
            pad_top, pad_bottom, pad_left, pad_right,
            BLOCK=BLOCK,
        )
        return out
