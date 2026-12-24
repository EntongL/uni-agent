import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_cos_kernel(X_ptr, OUT_ptr,
                     C, H, W,
                     BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_b = tl.program_id(2)

    h_offsets = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w_offsets = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # X shape: (B, C, H, W)
    # For each (b, h, w), compute mean over C, then cos
    # Load tile: (C, BLOCK_H, BLOCK_W)
    c_offsets = tl.arange(0, C)

    # Build indices: X[b, c, h, w]
    # stride: b -> C*H*W, c -> H*W, h -> W, w -> 1
    x_ptrs = X_ptr + pid_b * (C * H * W) \
                    + c_offsets[:, None, None] * (H * W) \
                    + h_offsets[None, :, None] * W \
                    + w_offsets[None, None, :]

    mask_h = h_offsets < H
    mask_w = w_offsets < W
    mask = mask_h[:, None] & mask_w[None, :]  # (BLOCK_H, BLOCK_W)
    # Expand to 3D: (C, BLOCK_H, BLOCK_W)
    mask_3d = tl.broadcast_to(mask[None, :, :], (C, BLOCK_H, BLOCK_W))

    x_vals = tl.load(x_ptrs, mask=mask_3d, other=0.0)

    # Mean over channel dim (dim 0)
    mean_vals = tl.sum(x_vals, axis=0) / C  # (BLOCK_H, BLOCK_W)

    # Apply cos
    result = tl.cos(mean_vals)

    # OUT shape: (B, 1, H, W)
    out_ptrs = OUT_ptr + pid_b * (H * W) \
                     + h_offsets[:, None] * W \
                     + w_offsets[None, :]

    tl.store(out_ptrs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, kernel_size, stride, padding):
        super().__init__()
        self.input_channels = input_channels

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        BLOCK_H = 16
        BLOCK_W = 16

        grid = (triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W), B)

        _mean_cos_kernel[grid](
            x, out,
            C, H, W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
