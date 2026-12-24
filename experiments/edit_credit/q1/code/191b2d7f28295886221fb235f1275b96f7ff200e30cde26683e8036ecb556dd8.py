import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_nearest_kernel(
    in_ptr, out_ptr,
    C, H, W,  # input spatial/channel dims
    OCH, OCW,  # output spatial/channel dims (H*scale, W*scale)
    scale,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    n_out = OCH * OCW
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_out

    # linear index over [B, C, OCH, OCW]; B = total // (C * OCH * OCW)
    ow = offs % OCW
    tmp = offs // OCW
    oh = tmp % OCH
    bc = tmp // OCH
    c = bc % C
    b = bc // C

    # nearest neighbor source coords (scale == 2)
    sh = oh // scale
    sw = ow // scale

    in_off = ((b * C + c) * H + sh) * W + sw
    val = tl.load(in_ptr + in_off, mask=mask)
    val = tl.where(mask, val, 0.0)
    tl.store(out_ptr + offs, -val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        scale = int(self.scale_factor)
        B, C, H, W = x.shape
        OCH = H * scale
        OCW = W * scale
        out = torch.empty((B, C, OCH, OCW), device=x.device, dtype=x.dtype)
        n_out = OCH * OCW
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_out, BLOCK_SIZE),)
        _upsample_neg_nearest_kernel[grid](
            x, out,
            C, H, W,
            OCH, OCW,
            scale,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
