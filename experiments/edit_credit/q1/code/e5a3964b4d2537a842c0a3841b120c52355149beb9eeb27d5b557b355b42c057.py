import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad2d_gt_kernel(
    X_ptr, OUT_ptr,
    B, C, H_in, W_in,
    H_out, W_out,
    pad_left, pad_top,
    threshold,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_bc = tl.program_id(2)

    b = pid_bc // C
    c = pid_bc % C

    h_start = pid_h * BLOCK_H
    w_start = pid_w * BLOCK_W

    h_offsets = h_start + tl.arange(0, BLOCK_H)
    w_offsets = w_start + tl.arange(0, BLOCK_W)

    # Input coordinates
    h_in = h_offsets - pad_top
    w_in = w_offsets - pad_left

    # Mask for valid output positions
    mask_h = h_offsets < H_out
    mask_w = w_offsets < W_out

    # Mask for positions that come from the original (non-padded) region
    valid_h = (h_offsets >= pad_top) & (h_offsets < pad_top + H_in)
    valid_w = (w_in >= 0) & (w_in < W_in)

    mask_2d = mask_h[:, None] & mask_w[None, :]
    valid_2d = (valid_h[:, None] & valid_w[None, :]) & mask_2d

    # Source pointer base for this (b, c)
    # x is contiguous (B, C, H_in, W_in)
    x_base = X_ptr + (b * C + c) * H_in * W_in

    # Load values; for padded regions we don't care about the value since result is False
    h_in_clamped = tl.where(valid_h, h_in, 0)
    w_in_clamped = tl.where(valid_w, w_in, 0)

    vals = tl.load(
        x_base + h_in_clamped[:, None] * W_in + w_in_clamped[None, :],
        mask=valid_2d,
        other=0.0,
    )

    result = (vals > threshold) & valid_2d

    # Output pointer: out is (B, C, H_out, W_out) contiguous
    out_base = OUT_ptr + (b * C + c) * H_out * W_out
    out_ptrs = out_base + h_offsets[:, None] * W_out + w_offsets[None, :]

    tl.store(out_ptrs, result.to(tl.int8), mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, padding_size, threshold):
        super().__init__()
        self.pad_left = padding_size[0]
        self.pad_right = padding_size[1]
        self.pad_top = padding_size[2]
        self.pad_bottom = padding_size[3]
        self.threshold = threshold

    def forward(self, x):
        B, C, H_in, W_in = x.shape
        pad_left = self.pad_left
        pad_top = self.pad_top
        H_out = H_in + self.pad_top + self.pad_bottom
        W_out = W_in + self.pad_left + self.pad_right

        out = torch.empty((B, C, H_out, W_out), device=x.device, dtype=torch.bool)

        BLOCK_H = 8
        BLOCK_W = 32

        grid = (
            triton.cdiv(H_out, BLOCK_H),
            triton.cdiv(W_out, BLOCK_W),
            B * C,
        )

        _zeropad2d_gt_kernel[grid](
            x, out,
            B, C, H_in, W_in,
            H_out, W_out,
            pad_left, pad_top,
            self.threshold,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )

        return out
