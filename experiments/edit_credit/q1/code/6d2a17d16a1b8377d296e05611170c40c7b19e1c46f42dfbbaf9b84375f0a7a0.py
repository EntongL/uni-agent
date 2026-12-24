import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_nearest_kernel(
    in_ptr, out_ptr,
    C, H, W,
    OCH, OCW,
    scale,
    total_out,
    BLOCK_SIZE: tl.constexpr,
):
    # linear index over flattened [B, C, OCH, OCW]
    idx = tl.program_id(0).to(tl.int32) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int32)
    mask = idx < total_out

    ow = idx % OCW
    tmp = idx // OCW
    oh = tmp % OCH
    bc = tmp // OCH
    c = bc % C
    b = bc // C

    sh = oh // scale
    sw = ow // scale

    in_off = ((b * C + c) * H + sh) * W + sw
    val = tl.load(in_ptr + in_off, mask=mask, other=0.0)
    tl.store(out_ptr + idx, -val, mask=mask)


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
        total_out = B * C * OCH * OCW
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)
        _upsample_neg_nearest_kernel[grid](
            x, out,
            C, H, W,
            OCH, OCW,
            scale,
            total_out,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
