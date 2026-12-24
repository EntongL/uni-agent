import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(
    input_ptr, output_ptr,
    batch_size, channels, height, width,
    kernel_h, kernel_w, stride_h, stride_w,
    padding,
    num_spatial_out_h, num_spatial_out_w,
    TILE_H: tl.constexpr,
    TILE_W: tl.constexpr,
):
    # Each program handles one (batch, channel) pair.
    # It writes kernel_h * kernel_w * num_spatial_out_h * num_spatial_out_w values.
    pid = tl.program_id(0)
    b = pid // channels
    c = pid % channels

    input_row_ptr = input_ptr + (b * channels + c) * height * width

    for oh in range(0, num_spatial_out_h, TILE_H):
        for ow in range(0, num_spatial_out_w, TILE_W):
            # For each spatial output position (oh + ih, ow + iw),
            # write kernel_h * kernel_w values to output[b, c*kh*kw + kh_idx*kw + kw_idx, spatial_idx]
            for kh_idx in range(kernel_h):
                for kw_idx in range(kernel_w):
                    # source position in padded input
                    src_h = oh + kh_idx * stride_h - padding
                    src_w = ow + kw_idx * stride_w - padding

                    # output channel index for this kernel position
                    oc = c * kernel_h * kernel_w + kh_idx * kernel_w + kw_idx

                    # output spatial index
                    # l = oh * num_spatial_out_w + ow
                    # We write a tile of TILE_H x TILE_W values
                    # output[b, oc, (oh+i)*num_spatial_out_w + (ow+j)]
                    # = input[b, c, src_h + i*stride_h, src_w + j*stride_w]

                    # Load input tile
                    # Input position: (src_h + i*stride_h, src_w + j*stride_w) for i in [0, TILE_H), j in [0, TILE_W)
                    # But we need to handle bounds: src_h + i*stride_h must be in [0, height)
                    # and src_w + j*stride_w must be in [0, width)
                    # Since padding is applied, out-of-bounds should be 0.

                    # Actually, let me reconsider. The output spatial index l = oh_out * num_spatial_out_w + ow_out
                    # where oh_out ranges over [0, num_spatial_out_h) and ow_out over [0, num_spatial_out_w).
                    # For a given (kh_idx, kw_idx), the source is at:
                    #   src_h = oh_out * stride_h + kh_idx - padding
                    #   src_w = ow_out * stride_w + kw_idx - padding
                    # So for a tile of output positions (oh + i, ow + j):
                    #   src_h_i = (oh + i) * stride_h + kh_idx - padding
                    #   src_w_j = (ow + j) * stride_w + kw_idx - padding

                    # We need to load input[b, c, src_h_i, src_w_j] for all i, j in tile
                    # and store to output[b, oc, (oh+i)*num_spatial_out_w + (ow+j)]

                    # Build the input indices
                    ih = tl.arange(0, TILE_H)
                    iw = tl.arange(0, TILE_W)

                    in_h = (oh + ih) * stride_h + kh_idx - padding
                    in_w = (ow + iw) * stride_w + kw_idx - padding

                    # Bounds check for input
                    mask_h = (in_h >= 0) & (in_h < height)
                    mask_w = (in_w >= 0) & (in_w < width)
                    mask = mask_h[:, None] & mask_w[None, :]

                    # Load from input
                    in_idx = in_h[:, None] * width + in_w[None, :]
                    vals = tl.load(input_row_ptr + in_idx, mask=mask, other=0.0)

                    # Store to output
                    # output[b, oc, (oh+i)*num_spatial_out_w + (ow+j)]
                    out_spatial = (oh + ih)[:, None] * num_spatial_out_w + (ow + iw)[None, :]
                    out_idx = (b * channels * kernel_h * kernel_w + oc) * (num_spatial_out_h * num_spatial_out_w) + out_spatial
                    tl.store(output_ptr + out_idx, vals)


def _unfold(
    input_tensor: torch.Tensor,
    kernel_size: int,
    stride: int,
    padding: int,
) -> torch.Tensor:
    batch_size, channels, height, width = input_tensor.shape
    if isinstance(kernel_size, (tuple, list)):
        kh, kw = kernel_size
    else:
        kh, kw = kernel_size, kernel_size
    if isinstance(stride, (tuple, list)):
        sh, sw = stride
    else:
        sh, sw = stride, stride

    out_h = (height + 2 * padding - kh) // sh + 1
    out_w = (width + 2 * padding - kw) // sw + 1
    num_spatial = out_h * out_w

    output = torch.empty(
        (batch_size, channels * kh * kw, num_spatial),
        dtype=input_tensor.dtype,
        device=input_tensor.device,
    )

    # Grid: one program per (batch, channel)
    grid = (batch_size * channels,)

    # Choose tile sizes
    TILE_H = 8
    TILE_W = 8

    _unfold_kernel[grid](
        input_tensor, output,
        batch_size, channels, height, width,
        kh, kw, sh, sw,
        padding,
        out_h, out_w,
        TILE_H=TILE_H,
        TILE_W=TILE_W,
    )

    return output


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        return _unfold(input_tensor, self.kernel_size, self.stride, self.padding)
