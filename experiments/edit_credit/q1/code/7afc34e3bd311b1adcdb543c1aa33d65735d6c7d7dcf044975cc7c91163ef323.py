import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_flip_kernel(
    x_ptr, out_ptr,
    B, C, H, W,          # input dims
    OH, OW,              # output spatial dims = H+4, W+4
    C_HW_W,              # = C*H*W
    C_OH_OW,             # = C*OH*OW
    HW,                  # = H*W
    pad_val,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W
    h = h0 + tl.arange(0, BLOCK_H)
    w = w0 + tl.arange(0, BLOCK_W)

    in_h = h - 2
    in_w = w - 2

    mask_h = (h < OH)
    mask_w = (w < OW)
    store_mask = mask_h[:, None] & mask_w[None, :]

    src_valid = (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < W)
    src_valid2d = (src_valid[:, None] & mask_h[:, None]) & mask_w[None, :]

    # Clamp to a safe in-bounds source coordinate for the masked load.
    xh = tl.maximum(in_h, 0).to(tl.int64)
    xw = tl.maximum(in_w, 0).to(tl.int64)
    xh_row = xh[:, None]
    xw_col = xw[None, :]

    for b in range(B):
        b_in = B - 1 - b
        b_in_i = tl.cast(b_in, tl.int64)
        for c in range(C):
            c_in = C - 1 - c
            c_in_i = tl.cast(c_in, tl.int64)

            # out[b,c,h,w] = pad[B-1-b, C-1-c, h, w] = x[B-1-b, C-1-c, h-2, w-2].
            # Source flat offset (spatial terms share the in-kernel output coords).
            src_off = (
                b_in_i * C_HW_W
                + c_in_i * HW
                + xh_row * W
                + xw_col
            )
            vals = tl.load(x_ptr + src_off, mask=src_valid2d, other=0)
            out_vals = tl.where(src_valid2d, vals, pad_val)

            ooff = (
                tl.cast(b, tl.int64) * C_OH_OW
                + tl.cast(c, tl.int64) * (OH * OW)
                + xh_row * OW
                + xw_col
            )
            tl.store(out_ptr + ooff, out_vals, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        pad = 2
        OH = H + 2 * pad
        OW = W + 2 * pad

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_H = 32
        BLOCK_W = 32
        grid = (triton.cdiv(OH, BLOCK_H), triton.cdiv(OW, BLOCK_W))
        _pad_flip_kernel[grid](
            x, out,
            B, C, H, W,
            OH, OW,
            C * H * W,
            C * OH * OW,
            H * W,
            self.padding_value,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
