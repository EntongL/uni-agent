import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool1d_kernel(
    x_ptr, out_ptr,
    batch, in_channels, in_len, pool_len,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, channel) pair
    b = pid // in_channels
    c = pid % in_channels
    # compute output positions for this channel
    # AdaptiveAvgPool1d: output[i] = mean over input range
    # start = i * in_len // pool_len, end = (i+1) * in_len // pool_len
    for i in range(pool_len):
        start = i * in_len // pool_len
        end = (i + 1) * in_len // pool_len
        # sum over [start, end)
        total = tl.zeros((BLOCK,), dtype=tl.float32)
        for s in range(start, end):
            total += tl.load(x_ptr + (b * in_channels + c) * in_len + s)
        count = end - start
        result = tl.sum(total) / count
        tl.store(out_ptr + (b * in_channels + c) * pool_len + i, result)


@triton.jit
def _conv1d_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch, in_channels, out_channels, pool_len, kernel_size,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, output_channel) pair
    b = pid // out_channels
    oc = pid % out_channels
    out_len = pool_len - kernel_size + 1
    for o in range(out_len):
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for ic in range(in_channels):
            for k in range(kernel_size):
                val = tl.load(x_ptr + (b * in_channels + ic) * pool_len + (o + k))
                w = tl.load(weight_ptr + oc * in_channels * kernel_size + ic * kernel_size + k)
                acc += val * w
        result = tl.sum(acc)
        bias_val = tl.load(bias_ptr + oc)
        tl.store(out_ptr + (b * out_channels + oc) * out_len + o, result + bias_val)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size, pool_length, bias_shape):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.kernel_size = kernel_size
        self.pool_length = pool_length
        self.bias = nn.Parameter(torch.randn(bias_shape))
        # conv weight: (out_channels, in_channels, kernel_size)
        self.weight = nn.Parameter(torch.randn(output_channels, input_channels, kernel_size))

    def forward(self, x):
        batch, in_channels, in_len = x.shape
        pool_len = self.pool_length
        out_channels = self.output_channels
        kernel_size = self.kernel_size

        # Step 1: AdaptiveAvgPool1d
        pooled = torch.empty((batch, in_channels, pool_len), device=x.device, dtype=x.dtype)
        grid_pool = (batch * in_channels,)
        _adaptive_avg_pool1d_kernel[grid_pool](
            x, pooled,
            batch, in_channels, in_len, pool_len,
            BLOCK=1,
        )

        # Step 2: Conv1d + bias
        out_len = pool_len - kernel_size + 1
        out = torch.empty((batch, out_channels, out_len), device=x.device, dtype=x.dtype)
        grid_conv = (batch * out_channels,)
        _conv1d_kernel[grid_conv](
            pooled, self.weight, self.bias, out,
            batch, in_channels, out_channels, pool_len, kernel_size,
            BLOCK=1,
        )

        return out
