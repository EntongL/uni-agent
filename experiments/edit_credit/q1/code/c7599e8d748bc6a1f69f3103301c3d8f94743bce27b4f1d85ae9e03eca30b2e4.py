import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pixelshuffle_kernel(Xp, Op,
                              B, C_in, H, W,
                              C_out, r,
                              BLOCK_B: tl.constexpr,
                              BLOCK_CO: tl.constexpr,
                              BLOCK_H: tl.constexpr,
                              BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_co = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_co = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    r2 = r * r
    Hout = H * r
    Wout = W * r

    mask_b = offs_b[:, None, None, None] < B
    mask_co = offs_co[None, :, None, None] < C_out
    mask_h = offs_h[None, None, :, None] < H
    mask_w = offs_w[None, None, None, :] < W
    m = mask_b & mask_co & mask_h & mask_w

    for ri in tl.static_range(r):
        for wi in tl.static_range(r):
            src_ch = offs_co * r2 + (ri * r + wi)  # [BLOCK_CO]
            sh = offs_h * r + ri
            sw = offs_w * r + wi

            src_off = (offs_b[:, None, None, None] * (C_in * H * W)
                       + src_ch[None, :, None, None] * (H * W)
                       + offs_h[None, None, :, None] * W
                       + offs_w[None, None, None, :])
            xv = tl.load(Xp + src_off, mask=m, other=0.0)
            xv = tl.maximum(xv, 0.0)

            dst_off = (offs_b[:, None, None, None] * (C_out * Hout * Wout)
                       + offs_co[None, :, None, None] * (Hout * Wout)
                       + sh[None, None, :, None] * Wout
                       + sw[None, None, None, :])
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

        BLOCK_B = 1
        BLOCK_CO = triton.next_power_of_2(max(1, min(C_out, 4)))
        BLOCK_H = 8
        BLOCK_W = 8

        grid = (triton.cdiv(B, BLOCK_B),
                triton.cdiv(C_out, BLOCK_CO),
                triton.cdiv(H, BLOCK_H),
                triton.cdiv(W, BLOCK_W))
        _relu_pixelshuffle_kernel[(grid,)](
            x, out,
            B, C_in, H, W,
            C_out, r,
            BLOCK_B=BLOCK_B, BLOCK_CO=BLOCK_CO,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
