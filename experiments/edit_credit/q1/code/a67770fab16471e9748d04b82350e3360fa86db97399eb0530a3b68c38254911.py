import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(
    x_ptr, out_ptr,
    height, width,
    ksize: tl.constexpr,
    stride: tl.constexpr,
    padding: tl.constexpr,
    out_height, out_width,
    channels,
    BLOCK_OW: tl.constexpr,
):
    # grid: (batch * channels * out_height, )
    # each program handles one (b, c, oy) and loops over ox
    pid = tl.program_id(0)
    oy = pid % out_height
    bc = pid // out_height
    c = bc % channels
    b = bc // channels

    base = (b * channels + c) * height * width
    in_row_start = oy * stride - padding

    # out_base for this (b, c, oy):
    # out[b, c*ksize*ksize + ky*ksize + kx, oy*out_width + ox]
    # flat index = ((b * channels + c) * ksize*ksize + ky*ksize + kx) * out_height*out_width + oy*out_width + ox
    bc_out_base = (b * channels + c) * ksize * ksize * out_height * out_width

    for ox0 in range(0, out_width, BLOCK_OW):
        ox_off = tl.arange(0, BLOCK_OW)
        ox_mask = ox_off < out_width
        ox_idx = ox0 + ox_off

        for ky in tl.static_range(ksize):
            row = in_row_start + ky
            if (row >= 0) and (row < height):
                for kx in tl.static_range(ksize):
                    col = ox_idx + kx - padding
                    col_mask = (col >= 0) & (col < width) & ox_mask
                    val = tl.load(
                        x_ptr + base + row * width + col,
                        mask=col_mask,
                        other=0.0,
                    )
                    out_idx = bc_out_base + (ky * ksize + kx) * out_height * out_width + oy * out_width + ox_idx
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
        grid = (batch_size * channels * out_height,)
        _unfold_kernel[grid](
            input_tensor, out,
            height, width,
            ksize=ksize,
            stride=stride,
            padding=padding,
            out_height=out_height,
            out_width=out_width,
            channels=channels,
            BLOCK_OW=32,
        )
        return out
