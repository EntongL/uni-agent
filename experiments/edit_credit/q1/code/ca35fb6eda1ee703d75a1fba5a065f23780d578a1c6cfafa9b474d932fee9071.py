import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    x_ptr, out_ptr,
    num_batches, num_channels, height, width,
    kh: tl.constexpr, kw: tl.constexpr,
    tile_h: tl.constexpr, tile_w: tl.constexpr,
):
    # Each program handles one (batch, channel) plane, tiling the output spatially
    b = tl.program_id(0)
    c = tl.program_id(1)

    # Output spatial dims
    out_h = height - kh + 1
    out_w = width - kw + 1

    plane_ptr = x_ptr + (b * num_channels + c) * height * width

    oh_start = tl.program_id(2) * tile_h
    ow_start = tl.program_id(3) * tile_w

    for oh0 in range(oh_start, out_h, tile_h):
        for ow0 in range(ow_start, out_w, tile_w):
            # Output tile indices
            oh = oh0 + tl.arange(0, tile_h)
            ow = ow0 + tl.arange(0, tile_w)
            # Input window: for each output pixel (oh, ow), max over [oh..oh+kh-1, ow..ow+kw-1]
            # Load input patch: shape (tile_h, kh, tile_w, kw)
            ih = oh[:, None, None, None] + tl.arange(0, kh)[None, :, None, None]
            iw = ow[None, None, :, None] + tl.arange(0, kw)[None, None, None, :]
            # Bounds: oh < out_h, ow < out_w
            mask = (oh < out_h)[:, None, None, None] & (ow < out_w)[None, None, :, None]
            vals = tl.load(
                plane_ptr + ih * width + iw,
                mask=mask, other=float('-inf'),
            )
            # Max over kernel dims
            result = tl.max(vals, axis=(1, 3))
            # LeakyReLU with default negative_slope=0.01
            result = tl.where(result > 0, result, 0.01 * result)
            # ELU with default alpha=1.0
            result = tl.where(result > 0, result, tl.exp(result) - 1)
            # Store
            out_h_idx = oh
            out_w_idx = ow
            out_plane_ptr = out_ptr + (b * num_channels + c) * out_h * out_w
            tl.store(
                out_plane_ptr + out_h_idx * out_w + out_w_idx,
                result,
                mask=(out_h_idx < out_h)[:, None] & (out_w_idx < out_w)[None, :],
            )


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
        out = torch.empty((num_batches, num_channels, out_h, out_w), device=x.device, dtype=x.dtype)

        tile_h = 32
        tile_w = 32
        grid = (
            num_batches,
            num_channels,
            tl.cdiv(out_h, tile_h),
            tl.cdiv(out_w, tile_w),
        )
        # Cap grid to avoid exceeding 65535 programs
        # grid size = num_batches * num_channels * cdiv(out_h,tile_h) * cdiv(out_w,tile_w)
        # For our case: 16 * 3 * 8 * 8 = 3072, well within limits

        _maxpool_leakyrelu_elu_kernel[grid](
            x, out,
            num_batches, num_channels, height, width,
            kh=self.kh, kw=self.kw,
            tile_h=tile_h, tile_w=tile_w,
            num_warps=4,
        )
        return out
