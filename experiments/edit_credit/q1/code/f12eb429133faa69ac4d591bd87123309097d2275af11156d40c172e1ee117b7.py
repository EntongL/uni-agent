import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(x_ptr, out_ptr,
                    batch_size, channels, height, width,
                    kernel_size, stride, padding,
                    out_h, out_w,
                    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one output spatial position (oh, ow) for all batches/channels
    # out layout: [batch, channels * kernel_size * kernel_size, out_h * out_w]
    # we iterate over batches in a loop to keep grid manageable
    oh = pid // out_w
    ow = pid % out_w

    # for each batch
    for b in range(batch_size):
        # gather the kernel window
        for ky in tl.range(0, kernel_size):
            for kx in tl.range(0, kernel_size):
                src_y = oh * stride + ky - padding
                src_x = ow * stride + kx - padding
                # valid range
                y_mask = (src_y >= 0) & (src_y < height)
                x_mask = (src_x >= 0) & (src_x < width)
                # load channel values for this (ky, kx)
                for c in range(channels):
                    val = tl.load(x_ptr + ((b * channels + c) * height + src_y) * width + src_x,
                                  mask=y_mask & x_mask, other=0.0)
                    # output index: [b, c*ks*ks + ky*ks + kx, oh*out_w + ow]
                    out_idx = (b * (channels * kernel_size * kernel_size) +
                               (c * kernel_size + ky) * kernel_size + kx) * (out_h * out_w) + (oh * out_w + ow)
                    tl.store(out_ptr + out_idx, val)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        x = torch.arange(start, end, step)
        batch_size, channels, height, width = input_tensor.shape
        ks = self.kernel_size
        st = self.stride
        pad = self.padding
        out_h = (height + 2 * pad - ks) // st + 1
        out_w = (width + 2 * pad - ks) // st + 1
        out = torch.empty((batch_size, channels * ks * ks, out_h * out_w),
                          device=input_tensor.device, dtype=input_tensor.dtype)
        grid = (out_h * out_w,)
        _unfold_kernel[grid](
            input_tensor, out,
            batch_size, channels, height, width,
            ks, st, pad,
            out_h, out_w,
            BLOCK_H=1, BLOCK_W=1,
        )
        return out
