import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pixelshuffle_kernel(Xp, Op,
                              B, C_in, H, W,
                              C_out, n_co_blocks,
                              R: tl.constexpr,
                              BLOCK_CO: tl.constexpr,
                              BLOCK_H: tl.constexpr,
                              BLOCK_W: tl.constexpr):
    pid0 = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    pid_b = pid0 // n_co_blocks
    pid_co = pid0 % n_co_blocks

    offs_co = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    r = R
    r2 = r * r
    Hout = H * r
    Wout = W * r

    mask_co = offs_co[None, :, None] < C_out
    mask_h = offs_h[:, None, None] < H
    mask_w = offs_w[None, None, :] < W
    m = mask_co & mask_h & mask_w

    bCinHW = pid_b * (C_in * H * W)
    bCoHoutWout = pid_b * (C_out * Hout * Wout)

    for ri in tl.static_range(r):
        for wi in tl.static_range(r):
            src_ch = offs_co * r2 + (ri * r + wi)  # [BLOCK_CO]
            sh = offs_h * r + ri
            sw = offs_w * r + wi

            # tile shape [BLOCK_H, BLOCK_CO, BLOCK_W]
            src_off = (bCinHW
                       + src_ch[None, :, None] * (H * W)
                       + offs_h[:, None, None] * W
                       + offs_w[None, None, :])
            xv = tl.load(Xp + src_off, mask=m, other=0.0)
            xv = tl.maximum(xv, 0.0)

            dst_off = (bCoHoutWout
                       + offs_co[None, :, None] * (Hout * Wout)
                       + sh[:, None, None] * Wout
                       + sw[None, None, :])
            tl.store(Op + dst_off, xv, mask=m)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = upscale_factor

    def forward(self, x):
        r = self.r
        B, C_in, H, W = x.shape
        r2 = r * r
        C_out = C_in // r2
        Hout = H * r
        Wout = W * r
        out = torch.empty((B, C_out, Hout, Wout), device=x.device, dtype=x.dtype)

        BLOCK_CO = triton.next_power_of_2(max(1, C_out))
        BLOCK_H = 8
        BLOCK_W = 8
        n_co_blocks = triton.cdiv(C_out, BLOCK_CO)

        grid = (B * n_co_blocks,
                triton.cdiv(H, BLOCK_H),
                triton.cdiv(W, BLOCK_W))
        _relu_pixelshuffle_kernel[(grid,)](
            x, out,
            B, C_in, H, W,
            C_out, n_co_blocks,
            R=r,
            BLOCK_CO=BLOCK_CO,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
