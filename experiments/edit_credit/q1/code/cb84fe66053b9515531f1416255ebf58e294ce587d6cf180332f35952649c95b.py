import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixelshuffle_mean_kernel(
    x_ptr, out_ptr,
    B, CIN, H, W,
    r,          # upscale factor r
    Ho, Wo,     # output spatial = H*r, W*r
    inv_C,      # 1.0 / C as a float scalar
    C: tl.constexpr,      # C = CIN // (r*r)
    BLOCK_HO: tl.constexpr,
    BLOCK_WO: tl.constexpr,
):
    pid_y = tl.program_id(0)
    pid_x = tl.program_id(1)
    b = tl.program_id(2)

    r2 = r * r
    HW = H * W

    y_out = pid_y * BLOCK_HO + tl.arange(0, BLOCK_HO)   # [BH]
    x_out = pid_x * BLOCK_WO + tl.arange(0, BLOCK_WO)   # [BW]

    y0 = y_out[:, None] // r          # [BH,1]
    dy = y_out[:, None] % r           # [BH,1]
    x0 = x_out[None, :] // r          # [1,BW]
    dx = x_out[None, :] % r           # [1,BW]

    spatial_off = (y0 * W + x0)       # [BH,BW] broadcast
    ch_rem = dy * r + dx              # [BH,BW] broadcast  (dy*r + dx in [0,r2))

    b_off = b * CIN * HW

    mask_y = y_out[:, None] < Ho
    mask_x = x_out[None, :] < Wo
    mask2d = mask_y & mask_x          # [BH,BW]

    acc = tl.zeros((BLOCK_HO, BLOCK_WO), dtype=x_ptr.dtype.element_ty)
    for c in tl.static_range(C):
        ch = c * r2 + ch_rem          # [BH,BW]
        off = b_off + ch * HW + spatial_off   # [BH,BW]
        val = tl.load(x_ptr + off, mask=mask2d, other=0.0)
        acc += val

    acc = acc * inv_C

    out_off = b * (Ho * Wo) + (y_out[:, None] * Wo + x_out[None, :])
    tl.store(out_ptr + out_off, acc, mask=mask2d)


def _cdiv(a, b):
    return (a + b - 1) // b


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = int(upscale_factor)

    def forward(self, x):
        B, CIN, H, W = x.shape
        r = self.r
        r2 = r * r
        C = CIN // r2
        Ho = H * r
        Wo = W * r

        out = torch.empty((B, 1, Ho, Wo), device=x.device, dtype=x.dtype)

        BLOCK_HO = 8
        BLOCK_WO = 8
        grid = (_cdiv(Ho, BLOCK_HO), _cdiv(Wo, BLOCK_WO), B)
        _pixelshuffle_mean_kernel[grid](
            x, out,
            B, CIN, H, W,
            r,
            Ho, Wo,
            1.0 / float(C),
            C=C,
            BLOCK_HO=BLOCK_HO, BLOCK_WO=BLOCK_WO,
        )
        return out
