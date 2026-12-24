import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    x_ptr, out_ptr,
    num_batches, num_channels, height, width,
    kh, kw,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # Each program handles one (batch, channel) plane, tiling over output space
    batch = tl.program_id(0)
    channel = tl.program_id(1)

    # Input plane pointer for this (batch, channel)
    # x layout: (batch, channel, height, width)
    plane_offset = batch * num_channels * height * width + channel * height * width

    # Output height and width
    out_h = height - kh + 1
    out_w = width - kw + 1

    # Tile over output space
    for oh_start in range(0, out_h, BLOCK_H):
        for ow_start in range(0, out_w, BLOCK_W):
            # Output tile indices
            oh_idx = oh_start + tl.arange(0, BLOCK_H)
            ow_idx = ow_start + tl.arange(0, BLOCK_W)

            # Mask for valid output positions
            oh_mask = oh_idx < out_h
            ow_mask = ow_idx < out_w
            out_mask = oh_mask[:, None] & ow_mask[None, :]

            # Initialize max to negative infinity
            result = tl.full([BLOCK_H, BLOCK_W], float('-inf'), dtype=tl.float32)

            # Iterate over kernel window
            for kh_i in range(kh):
                for kw_i in range(kw):
                    # Input positions corresponding to this kernel offset
                    ih_idx = oh_idx + kh_i
                    iw_idx = ow_idx + kw_i

                    # Bounds check for input
                    ih_mask = (ih_idx < height) & (oh_idx >= 0)
                    iw_mask = (iw_idx < width) & (ow_idx >= 0)
                    in_mask = ih_mask[:, None] & iw_mask[None, :]

                    # Load input tile
                    in_offset = plane_offset + (ih_idx[:, None] * width + iw_idx[None, :])
                    in_mask_safe = in_mask & (ih_idx[:, None] < height) & (iw_idx[None, :] < width)
                    vals = tl.load(x_ptr + in_offset, mask=in_mask_safe, other=float('-inf'))

                    result = tl.maximum(result, vals)

            # Apply LeakyReLU: f(x) = x if x > 0 else 0.01 * x
            leaky = tl.where(result > 0, result, 0.01 * result)

            # Apply ELU: f(x) = x if x > 0 else expm1(x)
            elu = tl.where(leaky > 0, leaky, tl.exp(leaky) - 1)

            # Store output
            out_offset = plane_offset + (oh_idx[:, None] * out_w + ow_idx[None, :])
            tl.store(out_ptr + out_offset, elu, mask=out_mask)


def _next_pow2(n):
    result = 1
    while result < n:
        result *= 2
    return result


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh = kernel_size[0]
            self.kw = kernel_size[1]
        else:
            self.kh = kernel_size
            self.kw = kernel_size

    def forward(self, x):
        x = x.contiguous()
        num_batches, num_channels, height, width = x.shape
        out_h = height - self.kh + 1
        out_w = width - self.kw + 1
        out = torch.empty((num_batches, num_channels, out_h, out_w), dtype=x.dtype, device=x.device)

        BLOCK_H = 32
        BLOCK_W = 32

        grid = (num_batches, num_channels)
        _maxpool_leakyrelu_elu_kernel[grid](
            x, out,
            num_batches, num_channels, height, width,
            self.kh, self.kw,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
