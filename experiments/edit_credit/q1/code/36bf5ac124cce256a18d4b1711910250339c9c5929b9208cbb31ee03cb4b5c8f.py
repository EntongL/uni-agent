import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(input_ptr, out_ptr,
                    channels, height, width,
                    kernel_size, stride, padding,
                    out_h, out_w,
                    BLOCK_OW: tl.constexpr,
                    KERNEL: tl.constexpr):
    batch = tl.program_id(0)
    ch = tl.program_id(1)
    ow_block = tl.program_id(2)

    cols_per_ch = KERNEL * KERNEL
    total_cols = channels * cols_per_ch
    col_base = ch * cols_per_ch

    ow_start = ow_block * BLOCK_OW
    ow_mask = tl.arange(0, BLOCK_OW) < (out_w - ow_start)
    ow = ow_start + tl.arange(0, BLOCK_OW)

    for oh in range(out_h):
        in_h0 = oh * stride - padding
        in_w0 = ow * stride - padding  # [BLOCK_OW]
        for kh in tl.static_range(KERNEL):
            ih = in_h0 + kh
            ih_ok = (ih >= 0) & (ih < height)
            for kw in tl.static_range(KERNEL):
                iw = in_w0 + kw  # [BLOCK_OW]
                valid = ih_ok & (iw >= 0) & (iw < width) & ow_mask
                in_idx = ((batch * channels + ch) * height + ih) * width + iw
                val = tl.load(input_ptr + in_idx, mask=valid, other=0.0)
                col = col_base + kh * KERNEL + kw
                row = oh * out_w + ow  # [BLOCK_OW]
                out_idx = (batch * total_cols + col) * out_h * out_w + row
                tl.store(out_ptr + out_idx, val, mask=ow_mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        x = torch.arange(start, end, step)
        input_tensor = input_tensor.contiguous()
        batch_size, channels, height, width = input_tensor.shape
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        out_h = (height + 2 * padding - kernel_size) // stride + 1
        out_w = (width + 2 * padding - kernel_size) // stride + 1
        out = torch.empty((batch_size, channels * kernel_size * kernel_size, out_h * out_w),
                          device=input_tensor.device, dtype=input_tensor.dtype)
        BLOCK_OW = 32
        grid = (batch_size, channels, (out_w + BLOCK_OW - 1) // BLOCK_OW)
        _unfold_kernel[grid](
            input_tensor, out,
            channels, height, width,
            kernel_size, stride, padding,
            out_h, out_w,
            BLOCK_OW=BLOCK_OW,
            KERNEL=kernel_size,
        )
        return out
