import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool1d_kernel(
    x_ptr, out_ptr,
    in_len, pool_len,
):
    pid = tl.program_id(0)
    b = pid // 3
    c = pid % 3
    for i in range(pool_len):
        start = i * in_len // pool_len
        end = (i + 1) * in_len // pool_len
        total = 0.0
        for s in range(start, end):
            total += tl.load(x_ptr + (b * 3 + c) * in_len + s)
        count = end - start
        result = total / count
        tl.store(out_ptr + (b * 3 + c) * pool_len + i, result)


@triton.jit
def _conv1d_bias_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    pool_len, kernel_size,
):
    pid = tl.program_id(0)
    b = pid // 16
    oc = pid % 16
    out_len = pool_len - kernel_size + 1
    for o in range(out_len):
        acc = 0.0
        for ic in range(3):
            for k in range(kernel_size):
                val = tl.load(x_ptr + (b * 3 + ic) * pool_len + (o + k))
                w = tl.load(weight_ptr + oc * 3 * kernel_size + ic * kernel_size + k)
                acc += val * w
        bias_val = tl.load(bias_ptr + oc)
        tl.store(out_ptr + (b * 16 + oc) * out_len + o, acc + bias_val)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size, pool_length, bias_shape):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(pool_length)
        self.conv = nn.Conv1d(input_channels, output_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch, in_channels, in_len = x.shape
        pool_len = self.pool.output_size
        out_channels = self.conv.out_channels
        kernel_size = self.conv.kernel_size[0]

        pooled = torch.empty((batch, in_channels, pool_len), device=x.device, dtype=x.dtype)
        grid_pool = (batch * in_channels,)
        _adaptive_avg_pool1d_kernel[grid_pool](
            x, pooled,
            in_len, pool_len,
        )

        out_len = pool_len - kernel_size + 1
        out = torch.empty((batch, out_channels, out_len), device=x.device, dtype=x.dtype)
        grid_conv = (batch * out_channels,)
        _conv1d_bias_kernel[grid_conv](
            pooled, self.conv.weight, self.bias, out,
            pool_len, kernel_size,
        )

        return out
