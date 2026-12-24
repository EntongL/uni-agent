import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad2d_gt_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    H_out, W_out,
    pad_top, pad_left,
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

    # Source coordinates
    h_src = h_offsets - pad_top
    w_src = w_offsets - pad_left

    # Valid mask for output boundaries
    h_mask = h_offsets < H_out
    w_mask = w_offsets < W_out

    # Valid mask for source (non-padded region)
    h_src_valid = (h_src >= 0) & (h_src < H)
    w_src_valid = (w_src >= 0) & (w_src < W)

    # Load from input: x[b, c, h_src, w_src]
    # x shape: (B, C, H, W)
    x_ptrs = x_ptr + (b * C + c) * H * W + h_src[:, None] * W + w_src[None, :]

    mask = (h_mask[:, None] & h_src_valid[:, None]) & (w_mask[None, :] & w_src_valid[None, :])

    vals = tl.load(x_ptrs, mask=mask, other=0.0)

    # Compare with threshold
    result = vals > threshold

    # For padded positions, value is 0, so 0 > threshold (threshold=0.5) is False
    # We already handle this: padded positions get other=0.0, and 0.0 > 0.5 = False
    # But we need to make sure padded positions are False regardless
    # Actually if threshold could be negative, 0 > negative would be True
    # So let's explicitly zero out padded positions
    padded_mask = (h_src_valid[:, None] & w_src_valid[None, :])
    result = tl.where(padded_mask & mask, result, 0.0)

    # Store to output: out[b, c, h_out, w_out]
    out_ptrs = out_ptr + (b * C + c) * H_out * W_out + h_offsets[:, None] * W_out + w_offsets[None, :]
    store_mask = h_mask[:, None] & w_mask[None, :]
    tl.store(out_ptrs, result.to(out_ptr.dtype.element_ty), mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, threshold):
        super().__init__()
        # padding_size for ZeroPad2d is (left, right, top, bottom)
        self.pad_left = padding_size[0]
        self.pad_right = padding_size[1]
        self.pad_top = padding_size[2]
        self.pad_bottom = padding_size[3]
        self.threshold = threshold

    def forward(self, x):
        B, C, H, W = x.shape
        H_out = H + self.pad_top + self.pad_bottom
        W_out = W + self.pad_left + self.pad_right

        # Output is boolean tensor
        out = torch.empty((B, C, H_out, W_out), dtype=torch.bool, device=x.device)

        BLOCK_H = 32
        BLOCK_W = 32

        grid_h = triton.cdiv(H_out, BLOCK_H)
        grid_w = triton.cdiv(W_out, BLOCK_W)
        grid_bc = B * C

        _zeropad2d_gt_kernel[(grid_h, grid_w, grid_bc)](
            x, out,
            B, C, H, W,
            H_out, W_out,
            self.pad_top, self.pad_left,
            self.threshold,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )

        return out
