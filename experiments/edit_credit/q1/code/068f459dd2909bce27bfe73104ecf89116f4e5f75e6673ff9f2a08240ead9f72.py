import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixelshuffle_mean_kernel(
    x_ptr, out_ptr,
    B, C, H, W, r,
    H_out, W_out,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    # Output spatial tile indices
    h_offsets = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w_offsets = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # For each output position (y, x), compute:
    # h = y // r, i = y % r, w = x // r, j = x % r
    # result[b, 0, y, x] = (1/C) * sum_c x[b, c*r^2 + i*r + j, h, w]

    y_coords = h_offsets[:, None]  # (BLOCK_H, 1)
    x_coords = w_offsets[None, :]  # (1, BLOCK_W)

    h_idx = y_coords // r  # (BLOCK_H, 1)
    i_idx = y_coords % r   # (BLOCK_H, 1)
    w_idx = x_coords // r  # (1, BLOCK_W)
    j_idx = x_coords % r   # (1, BLOCK_W)

    # Masks for bounds
    mask_h = h_offsets < H_out
    mask_w = w_offsets < W_out
    mask_2d = mask_h[:, None] & mask_w[None, :]

    # We need to sum over C channels: for each c in [0, C)
    # channel_in = c * r^2 + i*r + j
    # input position: (b, channel_in, h_idx, w_idx)
    # x shape: (B, C*r^2, H, W), strides: (C*r^2*H*W, H*W, W, 1)

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)

    r2 = r * r
    # Loop over channels
    for c in tl.range(0, C):
        # channel_in = c * r^2 + i*r + j
        # i is (BLOCK_H, 1), j is (1, BLOCK_W)
        # channel_in shape: (BLOCK_H, BLOCK_W)
        ch_in = c * r2 + i_idx * r + j_idx  # (BLOCK_H, BLOCK_W) via broadcasting

        # Input coords: h_idx (BLOCK_H,1), w_idx (1,BLOCK_W) -> broadcast to (BLOCK_H, BLOCK_W)
        # x[b, ch_in, h, w]
        # offset = b * (C*r2*H*W) + ch_in * (H*W) + h * W + w
        x_offset = (pid_b * (C * r2) + ch_in) * (H * W) + h_idx * W + w_idx

        # Need element-wise mask: h_idx < H and w_idx < W (input bounds)
        # h_idx is derived from y//r, and y < H_out = H*r, so h_idx < H always
        # w_idx similarly < W
        # But we still need mask_2d for output bounds
        vals = tl.load(x_ptr + x_offset, mask=mask_2d, other=0.0)
        acc += vals

    acc = acc / C

    # Store to out: shape (B, 1, H_out, W_out)
    # out[b, 0, y, x] offset = b * (1 * H_out * W_out) + 0 * (H_out*W_out) + y * W_out + x
    out_offset = pid_b * (H_out * W_out) + h_offsets[:, None] * W_out + w_offsets[None, :]
    tl.store(out_ptr + out_offset, acc, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = upscale_factor

    def forward(self, x):
        B, C_r2, H, W = x.shape
        r = self.r
        C = C_r2 // (r * r)
        H_out = H * r
        W_out = W * r

        out = torch.empty((B, 1, H_out, W_out), dtype=x.dtype, device=x.device)

        BLOCK_H = 16
        BLOCK_W = 16

        grid = (B, triton.cdiv(H_out, BLOCK_H), triton.cdiv(W_out, BLOCK_W))
        _pixelshuffle_mean_kernel[grid](
            x, out,
            B, C, H, W, r,
            H_out, W_out,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
