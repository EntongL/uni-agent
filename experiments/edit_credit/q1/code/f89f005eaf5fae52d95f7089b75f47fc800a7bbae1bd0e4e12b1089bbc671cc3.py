import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_pad_kernel(x_ptr, out_ptr,
                    B, C, H, W, OH, OW,
                    padding_value,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    # total output elements
    # out shape: (B, C, OH, OW)
    # We linearize output and each program handles a tile
    total = B * C * OH * OW
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # decompose linear index into (b, c, oh, ow)
    # linear = ((b * C + c) * OH + oh) * OW + ow
    ow = offs % OW
    tmp = offs // OW
    oh = tmp % OH
    tmp2 = tmp // OH
    c = tmp2 % C
    b = tmp2 // C

    # input spatial coords: ih = oh - 1, iw = ow - 1
    ih = oh - 1
    iw = ow - 1

    # valid interior?
    interior = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    # input linear index: ((b * C + c) * H + ih) * W + iw
    in_lin = ((b * C + c) * H + ih) * W + iw
    in_mask = mask & interior
    x_val = tl.load(x_ptr + in_lin, mask=in_mask, other=0.0)
    exp_val = tl.exp(x_val)

    pad_val = tl.full((BLOCK_SIZE,), padding_value, dtype=x_val.dtype)
    result = tl.where(interior & mask, exp_val, pad_val)

    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, padding_value):
        super().__init__()
        self.in_channels = in_channels
        self.padding_value = padding_value

    def forward(self, x):
        B, C, H, W = x.shape
        OH = H + 2
        OW = W + 2
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)
        total = B * C * OH * OW
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _exp_pad_kernel[grid](x, out, B, C, H, W, OH, OW,
                             self.padding_value, BLOCK_SIZE=BLOCK_SIZE)
        return out
