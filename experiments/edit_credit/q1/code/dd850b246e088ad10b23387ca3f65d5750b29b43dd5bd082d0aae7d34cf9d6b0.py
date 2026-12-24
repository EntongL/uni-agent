import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    ksize, stride, padding,
    out_height, out_width,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, channel) plane
    plane = pid
    b = plane // channels
    c = plane % channels

    # base offset into input for this plane
    base = (b * channels + c) * height * width

    # output base for this (batch, channel): b * (C*ksize*ksize) * (out_h*out_w) + c * ksize*ksize * (out_h*out_w)
    out_base = (b * channels * ksize * ksize + c * ksize * ksize) * (out_height * out_width)

    for oy in range(out_height):
        in_row_start = oy * stride - padding
        for ox in tl.range(0, out_width, BLOCK):
            ox_off = tl.arange(0, BLOCK)
            ox_mask = ox_off < out_width
            in_col = ox + ox_off - padding

            for ky in tl.range(0, ksize):
                row = in_row_start + ky
                row_mask = (row >= 0) & (row < height)
                for kx in tl.range(0, ksize):
                    col = in_col + kx
                    col_mask = (col >= 0) & (col < width) & ox_mask & row_mask
                    val = tl.load(
                        x_ptr + base + row * width + col,
                        mask=col_mask,
                        other=0.0,
                    )
                    # out index: out_base + (ky*ksize + kx) * (out_h*out_w) + oy*out_width + ox
                    out_idx = out_base + (ky * ksize + kx) * (out_height * out_width) + oy * out_width + ox_off
                    tl.store(
                        out_ptr + out_idx,
                        val,
                        mask=ox_mask,
                    )


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        batch_size, channels, height, width = input_tensor.shape
        ksize = self.kernel_size
        stride = self.stride
        padding = self.padding
        out_height = (height + 2 * padding - ksize) // stride + 1
        out_width = (width + 2 * padding - ksize) // stride + 1
        out = torch.empty(
            (batch_size, channels * ksize * ksize, out_height * out_width),
            device=input_tensor.device,
            dtype=input_tensor.dtype,
        )
        grid = (batch_size * channels,)
        _unfold_kernel[grid](
            input_tensor, out,
            batch_size, channels, height, width,
            ksize, stride, padding,
            out_height, out_width,
            BLOCK=32,
        )
        return out
