import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_avgpool1d_kernel(
    x_ptr, out_ptr,
    batch, channels, features,
    ceil_value,
    pool_size: tl.constexpr,
    stride: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, channel) row
    row = pid
    b = row // channels
    c = row % channels

    in_row = x_ptr + (b * channels + c) * features
    out_row = out_ptr + (b * channels + c) * (features // stride)

    # number of output positions
    out_len = (features - pool_size) // stride + 1

    for start in range(0, out_len, BLOCK_F):
        offs = start + tl.arange(0, BLOCK_F)
        mask = offs < out_len
        # gather pool window, ceil each element first, then average
        acc = tl.zeros((BLOCK_F,), dtype=tl.float32)
        for k in tl.static_range(pool_size):
            idx = offs * stride + k
            val = tl.load(in_row + idx, mask=mask & (idx < features), other=0.0)
            acc += tl.math.ceil(val * ceil_value)
        result = acc / pool_size
        tl.store(out_row + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, ceil_value, avg_pool_size):
        super().__init__()
        self.ceil_value = ceil_value
        self.stride = stride
        self.avg_pool_size = avg_pool_size

    def forward(self, x):
        batch, channels, features = x.shape
        out_len = (features - self.avg_pool_size) // self.stride + 1
        out = torch.empty((batch, channels, out_len), device=x.device, dtype=x.dtype)
        grid = (batch * channels,)
        _ceil_avgpool1d_kernel[grid](
            x, out,
            batch, channels, features,
            self.ceil_value,
            pool_size=self.avg_pool_size,
            stride=self.stride,
            BLOCK_F=64,
        )
        return out
