import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_unfold_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    kernel_size, stride, padding, dilation,
    out_h, out_w,
    BLOCK: tl.constexpr,
):
    # Each program handles one (n, oh, ow) output position.
    # Grid: (N * out_h * out_w,)
    pid = tl.program_id(0)
    ow = pid % out_w
    oh = (pid // out_w) % out_h
    n = pid // (out_w * out_h)

    # Output layout from F.unfold: (N, C * kernel_size * kernel_size, L)
    # where L = out_h * out_w. Element index for (n, c, kh, kw, l):
    #   ((c * kernel_size + kh) * kernel_size + kw) * L + l
    # where l = oh * out_w + ow
    l = oh * out_w + ow

    # Input position: ih = oh * stride - padding, jw = ow * stride - padding
    ih0 = oh * stride - padding
    jw0 = ow * stride - padding

    # For each channel and each (kh, kw) in the kernel, load the input value
    # at (n, c, ih0 + kh*dilation, jw0 + kw*dilation) with zero padding.
    for c in range(C):
        for kh in range(kernel_size):
            for kw in range(kernel_size):
                ih = ih0 + kh * dilation
                jw = jw0 + kw * dilation
                # Bounds check for padding
                valid = (ih >= 0) & (ih < H) & (jw >= 0) & (jw < W)
                # Load input value (scalar)
                in_idx = ((n * C + c) * H + ih) * W + jw
                val = tl.load(x_ptr + in_idx, mask=valid, other=0.0)
                # Apply tanh
                val = tl.math.tanh(val)
                # Store to output
                out_idx = (n * (C * kernel_size * kernel_size)
                           + (c * kernel_size + kh) * kernel_size + kw) * (out_h * out_w) + l
                tl.store(out_ptr + out_idx, val)


class ModelNew(nn.Module):
    def __init__(self, input_channels: int, kernel_size: int, stride: int, padding: int, dilation: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation

        out_h = (H + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
        out_w = (W + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

        out = torch.empty((N, C * kernel_size * kernel_size, out_h * out_w),
                          device=x.device, dtype=x.dtype)

        grid = (N * out_h * out_w,)
        _tanh_unfold_kernel[grid](
            x, out,
            N, C, H, W,
            kernel_size, stride, padding, dilation,
            out_h, out_w,
            BLOCK=1,
        )
        return out
