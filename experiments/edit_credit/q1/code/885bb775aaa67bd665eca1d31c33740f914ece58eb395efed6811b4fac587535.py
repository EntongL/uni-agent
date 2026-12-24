import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zero_pad2d_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    OH, OW,
    pad_w, pad_h,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * OH * OW
    mask = offs < total

    # Decompose linear index into (n, c, oh, ow)
    ow = offs % OW
    tmp = offs // OW
    oh = tmp % OH
    tmp = tmp // OH
    c = tmp % C
    n = tmp // C

    # Source coordinates
    sh = oh - pad_h
    sw = ow - pad_w

    in_bounds = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)

    # Source linear index
    src = ((n * C + c) * H + sh) * W + sw

    x_val = tl.load(x_ptr + src, mask=mask & in_bounds, other=0.0)
    tl.store(out_ptr + offs, x_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height

    def forward(self, x):
        N, C, H, W = x.shape
        pad_w = self.pad_width
        pad_h = self.pad_height
        OH = H + 2 * pad_h
        OW = W + 2 * pad_w
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)

        total = N * C * OH * OW
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _zero_pad2d_kernel[grid](
            x, out,
            N, C, H, W,
            OH, OW,
            pad_w, pad_h,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
