import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(
    input_ptr, output_ptr,
    batch_size, channels, height, width,
    kernel_size, stride, padding,
    out_rows,  # C * kH * kW
    L,  # number of spatial positions
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    """Each program handles one (batch, spatial_row, spatial_col) position."""
    batch_idx = tl.program_id(0)
    spatial_idx = tl.program_id(1)
    # spatial_idx indexes into the output spatial grid (out_h x out_w)
    out_w = (width + 2 * padding - kernel_size) // stride + 1
    out_h = spatial_idx // out_w
    out_w_idx = spatial_idx % out_w

    # Starting position in the padded input
    in_h = out_h * stride - padding
    in_w = out_w_idx * stride - padding

    # Write kernel_size x kernel_size patches for each channel
    for c in range(channels):
        for kh in range(kernel_size):
            for kw in range(kernel_size):
                ih = in_h + kh
                iw = in_w + kw
                # Check bounds (padding is zero)
                if (ih >= 0) & (ih < height) & (iw >= 0) & (iw < width):
                    val = tl.load(input_ptr + (batch_idx * channels + c) * height * width + ih * width + iw)
                else:
                    val = tl.zeros((), dtype=input_ptr.dtype.element_ty)
                out_ch = c * kernel_size * kernel_size + kh * kernel_size + kw
                tl.store(output_ptr + (batch_idx * out_rows + out_ch) * L + spatial_idx, val)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        batch_size, channels, height, width = input_tensor.shape
        out_rows = channels * self.kernel_size * self.kernel_size
        out_w = (width + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_h = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        L = out_h * out_w

        output = torch.empty((batch_size, out_rows, L), dtype=input_tensor.dtype, device=input_tensor.device)

        grid = (batch_size, L)
        _unfold_kernel[grid](
            input_tensor, output,
            batch_size, channels, height, width,
            self.kernel_size, self.stride, self.padding,
            out_rows, L,
            BLOCK_H=1, BLOCK_W=1,
        )
        return output
