import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_flat_kernel(
    x_ptr, out_ptr,
    total_elements,
    height, width,
    ksize, stride, padding,
    out_height, out_width,
    channels,
    BLOCK: tl.constexpr,
):
    # Each program handles a block of output elements
    # Output shape: [batch, C*ksize*ksize, out_h*out_w]
    # Total elements = batch * C * ksize*ksize * out_h * out_w
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < total_elements

    # Decompose flat index
    # out_flat = ((b * C + c) * ksize*ksize + p) * (out_h*out_w) + l
    # where p = ky*ksize + kx, l = oy*out_w + ox
    l = off % (out_height * out_width)
    p = (off // (out_height * out_width)) % (ksize * ksize)
    bc = off // ((ksize * ksize) * (out_height * out_width))
    c = bc % channels
    b = bc // channels

    oy = l // out_width
    ox = l % out_width
    ky = p // ksize
    kx = p % ksize

    in_row = oy * stride + ky - padding
    in_col = ox * stride + kx - padding

    valid = mask & (in_row >= 0) & (in_row < height) & (in_col >= 0) & (in_col < width)

    in_idx = (b * channels + c) * height * width + in_row * width + in_col
    val = tl.load(x_ptr + in_idx, mask=valid, other=0.0)
    tl.store(out_ptr + off, val, mask=mask)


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
        total_elements = batch_size * channels * ksize * ksize * out_height * out_width
        BLOCK = 256
        grid = ((total_elements + BLOCK - 1) // BLOCK,)
        _unfold_flat_kernel[grid](
            input_tensor, out,
            total_elements,
            height, width,
            ksize, stride, padding,
            out_height, out_width,
            channels,
            BLOCK=BLOCK,
        )
        return out
