import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_clamp_kernel(
    x_ptr, out_ptr,
    batch_size, in_channels, height,
    kernel_size, stride, padding,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, channel) pair
    b = pid // in_channels
    c = pid % in_channels

    # output length
    out_len = (height + 2 * padding - kernel_size) // stride + 1

    x_base = x_ptr + (b * in_channels + c) * height

    for o_start in range(0, out_len, BLOCK_H):
        o_idx = o_start + tl.arange(0, BLOCK_H)
        o_mask = o_idx < out_len

        # gather kernel window
        total = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in range(kernel_size):
            in_idx = o_idx * stride - padding + k
            in_mask = o_mask & (in_idx >= 0) & (in_idx < height)
            vals = tl.load(x_base + in_idx, mask=in_mask, other=0.0)
            total += vals

        result = total / kernel_size
        result = tl.minimum(tl.maximum(result, 0.0), 1.0)

        out_base = out_ptr + (b * in_channels + c) * out_len
        tl.store(out_base + o_idx, result, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_channels, height = x.shape
        out_len = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out = torch.empty((batch_size, in_channels, out_len), device=x.device, dtype=x.dtype)

        grid = (batch_size * in_channels,)
        _avgpool1d_clamp_kernel[grid](
            x, out,
            batch_size, in_channels, height,
            self.kernel_size, self.stride, self.padding,
            BLOCK_H=64,
        )
        return out
