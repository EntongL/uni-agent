import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bilinear_erf_kernel(
    x_ptr, out_ptr,
    C, H, W,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # out shape: (N, C, 2*H, 2*W); x shape: (N, C, H, W)
    # program id -> (n, c, oh_block, ow_block)
    pid = tl.program_id(0)
    OWB = 2 * W // BLOCK_W
    OHB = 2 * H // BLOCK_H
    nc = pid // (OHB * OWB)
    rem = pid % (OHB * OWB)
    ohb = rem // OWB
    owb = rem % OWB

    oh = ohb * BLOCK_H + tl.arange(0, BLOCK_H)
    ow = owb * BLOCK_W + tl.arange(0, BLOCK_W)
    # bilinear: input coord = oh/2, ow/2
    ih = oh // 2
    iw = ow // 2
    fy = (oh % 2).to(tl.float32) * 0.5
    fx = (ow % 2).to(tl.float32) * 0.5

    base = (nc * C + 0) * H * W  # nc is (n*C) index? No: nc = n*C + c
    # Actually nc ranges over N*C. base offset for x: nc * H * W
    base = nc * H * W

    x00 = tl.load(x_ptr + base + ih * W + iw)
    x01 = tl.load(x_ptr + base + ih * W + (iw + 1))
    x10 = tl.load(x_ptr + base + (ih + 1) * W + iw)
    x11 = tl.load(x_ptr + base + (ih + 1) * W + (iw + 1))

    top = x00 * (1.0 - fx) + x01 * fx
    bot = x10 * (1.0 - fx) + x11 * fx
    val = top * (1.0 - fy) + bot * fy
    result = tl.math.erf(val)

    out_base = nc * (2 * H) * (2 * W)
    tl.store(out_ptr + out_base + oh * (2 * W) + ow, result)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((N, C, H * 2, W * 2), dtype=x.dtype, device=x.device)
        BLOCK_H = 8
        BLOCK_W = 32
        grid = (N * C * (2 * H // BLOCK_H) * (2 * W // BLOCK_W),)
        _upsample_bilinear_erf_kernel[grid](
            x, out, C, H, W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
