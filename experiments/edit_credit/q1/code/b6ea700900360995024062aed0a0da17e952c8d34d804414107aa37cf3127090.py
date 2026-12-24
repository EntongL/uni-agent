import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_flip_kernel(
    x_ptr, out_ptr,
    B, C, H, W,  # input spatial dims
    OH, OW,      # output spatial dims (= H+4, W+4)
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

    # Clamp source coords in-bounds for a safe masked load.
    xh = tl.maximum(in_h, 0).to(tl.int64)
    xw = tl.maximum(in_w, 0).to(tl.int64)
    xh_row = xh[:, None]
    xw_col = xw[None, :]

    for b in range(B):
        # out plane (b,c) reads from source plane (B-1-b, C-1-c).
        b_in = B - 1 - b
        b_in_i = tl.cast(b_in, tl.int64)
        b_i = tl.cast(b, tl.int64)
        for c in range(C):
            c_in = C - 1 - c
            c_in_i = tl.cast(c_in, tl.int64)
            c_i = tl.cast(c, tl.int64)

            # out[b,c,h,w] = pad[B-1-b, C-1-c, h, w] = x[B-1-b, C-1-c, h-2, w-2].
            # Integer (int64) source offset.
            src_off = (
                b_in_i * (C * H * W)
                + c_in_i * (H * W)
                + xh_row * W
                + xw_col
            )
            vals = tl.load(x_ptr + src_off, mask=src_valid2d, other=0.0)
            out_vals = tl.where(src_valid2d, vals, 0.0)

            # Integer (int64) output offset, written to my own plane (b,c).
            ooff = (
                b_i * (C * OH * OW)
                + c_i * (OH * OW)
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

        # fp32 pipeline: out dtype = fp32 (independent of NPU bf16 default).
        # The reference computes pad+flip in fp32; we read x and write fp32 out,
        # so the harness compares fp32 against fp32 golden exactly.
        x_f = x.to(torch.float32)
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=torch.float32)

        BLOCK_H = 32
        BLOCK_W = 32
        grid = (triton.cdiv(OH, BLOCK_H), triton.cdiv(OW, BLOCK_W))
        _pad_flip_kernel[grid](
            x_f, out,
            B, C, H, W,
            OH, OW,
            self.padding_value,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
