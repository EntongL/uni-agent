import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bilinear_ln_2x_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    H_OUT, W_OUT,
    NT_H, NT_W,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_t = tl.program_id(1)
    # pid_t encodes (oh_tile, ow_tile) row-major over the tile grid
    nt_w = NT_W
    oh_tile = pid_t // nt_w
    ow_tile = pid_t % nt_w

    pid_b = pid_bc // C
    pid_c = pid_bc % C

    oh0 = oh_tile * BLOCK_H
    ow0 = ow_tile * BLOCK_W
    oh = oh0 + tl.arange(0, BLOCK_H)
    ow = ow0 + tl.arange(0, BLOCK_W)

    base = (pid_b * C + pid_c) * H * W

    # bilinear scale_factor=2.0 align_corners=False:
    # coord = (oh + 0.5) * 2.0 - 0.5 = 2*oh + 0.5
    # i0 = 2*oh, j0 = 2*ow, all bilinear weights 0.5
    i0 = 2 * oh
    j0 = 2 * ow

    oh_mask = oh < H_OUT
    ow_mask = ow < W_OUT
    i0_c = tl.minimum(i0, H - 1)
    j0_c = tl.minimum(j0, W - 1)

    ptr_i0j0 = x_ptr + (base + i0_c[:, None] * W + j0_c[None, :])
    ptr_i1j0 = x_ptr + (base + (i0_c + 1)[:, None] * W + j0_c[None, :])
    ptr_i0j1 = x_ptr + (base + i0_c[:, None] * W + (j0_c + 1)[None, :])
    ptr_i1j1 = x_ptr + (base + (i0_c + 1)[:, None] * W + (j0_c + 1)[None, :])

    m2d = oh_mask[:, None] & ow_mask[None, :]

    a = tl.load(ptr_i0j0, mask=m2d, other=0.0)
    b = tl.load(ptr_i1j0, mask=m2d, other=0.0)
    c = tl.load(ptr_i0j1, mask=m2d, other=0.0)
    d = tl.load(ptr_i1j1, mask=m2d, other=0.0)

    val = 0.25 * (a + b + c + d)
    ln = tl.where(val == 0.0, 0.0, 1.0)

    optr = out_ptr + (base + oh[:, None] * W_OUT + ow[None, :])
    tl.store(optr, ln, mask=m2d)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        B, C, H, W = x.shape
        H_OUT = int(H * self.scale_factor)
        W_OUT = int(W * self.scale_factor)
        x32 = x.contiguous()
        out = torch.empty((B, C, H_OUT, W_OUT), device=x.device, dtype=x.dtype)

        if self.scale_factor == 2.0 and self.mode == "bilinear" and not self.align_corners:
            BLOCK_H = 8
            BLOCK_W = 8
            NT_H = triton.cdiv(H_OUT, BLOCK_H)
            NT_W = triton.cdiv(W_OUT, BLOCK_W)
            grid = (B * C, NT_H * NT_W, 1)
            _bilinear_ln_2x_kernel[grid](
                x32, out, B, C, H, W, H_OUT, W_OUT, NT_H, NT_W,
                BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            )
        else:
            y = F.interpolate(x32, scale_factor=self.scale_factor, mode=self.mode,
                              align_corners=self.align_corners)
            out = torch.logical_not(y)
        return out
