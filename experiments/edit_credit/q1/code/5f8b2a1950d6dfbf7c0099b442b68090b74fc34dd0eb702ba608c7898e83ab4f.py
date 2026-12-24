import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_unfold_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    kernel_size, stride, padding, dilation,
    out_h, out_w,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Each program handles one (batch, output_h, output_w) position.
    # Total positions = batch_size * out_h * out_w
    pos_w = pid % out_w
    pos_h = (pid // out_w) % out_h
    batch = pid // (out_w * out_h)

    # For each channel and each kernel element, compute the source index.
    # Output layout of F.unfold: [batch, channels * kernel_h * kernel_w, L]
    # where L = out_h * out_w
    # out[batch, c * ksize + kh * ksize + kw, pos] = x[batch, c, h, w]
    # where h = pos_h * stride - padding + kh * dilation
    #       w = pos_w * stride - padding + kw * dilation

    for c in range(channels):
        for kh in range(kernel_size):
            for kw in range(kernel_size):
                h = pos_h * stride - padding + kh * dilation
                w = pos_w * stride - padding + kw * dilation
                # bounds check
                if (h >= 0) & (h < height) & (w >= 0) & (w < width):
                    val = tl.load(x_ptr + batch * channels * height * width
                                  + c * height * width
                                  + h * width + w)
                    val = tl.math.tanh(val)
                else:
                    val = tl.zeros((), dtype=x_ptr.dtype.element_ty)
                out_idx = (batch * channels * kernel_size * kernel_size
                           + c * kernel_size * kernel_size
                           + kh * kernel_size + kw) * out_h * out_w \
                          + pos_h * out_w + pos_w
                tl.store(out_ptr + out_idx, val)


class ModelNew(nn.Module):
    def __init__(self, input_channels: int, kernel_size: int, stride: int, padding: int, dilation: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.input_channels = input_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation

        out_h = (height + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
        out_w = (width + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

        out = torch.empty(
            (batch_size, channels * kernel_size * kernel_size, out_h * out_w),
            dtype=x.dtype, device=x.device,
        )

        total = batch_size * out_h * out_w
        grid = (total,)
        _tanh_unfold_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            kernel_size, stride, padding, dilation,
            out_h, out_w,
            BLOCK=1,
        )
        return out
