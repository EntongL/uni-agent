import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_avgpool1d_kernel(
    x_ptr,
    out_ptr,
    num_rows,
    width,
    out_width,
    kernel_size,
    stride,
    padding,
    scale,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // out_width
    ow = pid % out_width

    x_start = ow * stride - padding
    x_base = x_ptr + row * width

    kk = tl.arange(0, BLOCK_K)
    kmask = kk < kernel_size
    idx = x_start + kk
    mask = kmask & (idx >= 0) & (idx < width)
    vals = tl.load(x_base + idx, mask=mask, other=0.0)
    vals = tl.sin(vals)
    vals = tl.where(mask, vals, 0.0)
    acc = tl.sum(vals, axis=0)

    # NPU AvgPool1d divides by the fixed kernel_size, then reference divides by div_factor.
    result = acc * scale

    out_base = out_ptr + row * out_width
    tl.store(out_base + ow, result)


class ModelNew(nn.Module):
    def __init__(self, channels, kernel_size, stride, padding, div_factor):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.div_factor = div_factor

    def forward(self, x):
        batch_size, channels, width = x.shape
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1
        out = torch.empty((batch_size, channels, out_width),
                          dtype=x.dtype, device=x.device)

        num_rows = batch_size * channels
        BLOCK_K = triton.next_power_of_2(self.kernel_size)
        scale = 1.0 / (self.kernel_size * self.div_factor)
        _sin_avgpool1d_kernel[(num_rows,)](
            x, out,
            num_rows,
            width,
            out_width,
            self.kernel_size,
            self.stride,
            self.padding,
            scale,
            BLOCK_K=BLOCK_K,
            num_warps=1,
        )
        return out
