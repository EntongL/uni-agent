import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nearest_upsample_neg_kernel(
    x_ptr, out_ptr,
    C, H, W,          # input spatial dims
    SF,               # scale factor (int)
    Ho, Wo,           # output spatial dims (H*SF, W*SF)
    B,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # pid over flattened (B*C) plane index, then 2D tile over (Ho, Wo)
    pid_bc = tl.program_id(0)
    ph = tl.program_id(1)
    pw = tl.program_id(2)

    b = pid_bc // C
    c = pid_bc % C

    # base offset into x for plane (b,c)
    plane_base = pid_bc * H * W

    oh = ph * BLOCK_H + tl.arange(0, BLOCK_H)
    ow = pw * BLOCK_W + tl.arange(0, BLOCK_W)

    # nearest: source index = floor(oh / SF)
    sh = oh // SF
    sw = ow // SF

    # mask
    mask_h = oh < Ho
    mask_w = ow < Wo
    mask2d = mask_h[:, None] & mask_w[None, :]

    # load input tile: x[b, c, sh, sw]
    src = sh[:, None] * W + sw[None, :]
    x_val = tl.load(x_ptr + plane_base + src, mask=mask2d, other=0.0)

    out_val = -x_val

    # store into out[b, c, oh, ow]
    dst = oh[:, None] * Wo + ow[None, :]
    out_base = pid_bc * Ho * Wo
    tl.store(out_ptr + out_base + dst, out_val, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = int(scale_factor)
        self.mode = mode

    def forward(self, x):
        B, C, H, W = x.shape
        SF = self.scale_factor
        Ho = H * SF
        Wo = W * SF

        out = torch.empty((B, C, Ho, Wo), device=x.device, dtype=x.dtype)

        BLOCK_H = 32
        BLOCK_W = 32

        # round up tiles
        num_h_tiles = triton.cdiv(Ho, BLOCK_H)
        num_w_tiles = triton.cdiv(Wo, BLOCK_W)

        grid = (B * C, num_h_tiles, num_w_tiles)
        _nearest_upsample_neg_kernel[grid](
            x, out,
            C, H, W,
            SF,
            Ho, Wo,
            B,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
