import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_conv_bias_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch_size, input_channels, output_channels,
    sequence_length, pool_length, kernel_size,
):
    # Each program handles one (batch, output_channel) pair
    b = tl.program_id(0)
    oc = tl.program_id(1)

    out_len = pool_length - kernel_size + 1

    for j in range(out_len):
        acc = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)
        for c in range(input_channels):
            for k in range(kernel_size):
                idx = j + k
                start = idx * sequence_length // pool_length
                end = (idx + 1) * sequence_length // pool_length
                s = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)
                for t in range(start, end):
                    s += tl.load(x_ptr + b * input_channels * sequence_length + c * sequence_length + t)
                cnt = end - start
                pooled_val = s / cnt
                w = tl.load(weight_ptr + oc * input_channels * kernel_size + c * kernel_size + k)
                acc += w * pooled_val
        bias_val = tl.load(bias_ptr + oc)
        tl.store(out_ptr + b * output_channels * out_len + oc * out_len + j, acc + bias_val)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size, pool_length, bias_shape):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(pool_length)
        self.conv = nn.Conv1d(input_channels, output_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size = x.shape[0]
        sequence_length = x.shape[2]
        input_channels = x.shape[1]
        output_channels = self.conv.out_channels
        pool_length = self.pool.output_size
        kernel_size = self.conv.kernel_size[0]
        out_len = pool_length - kernel_size + 1
        out = torch.empty((batch_size, output_channels, out_len), device=x.device, dtype=x.dtype)
        grid = (batch_size, output_channels)
        _pool_conv_bias_kernel[grid](
            x, self.conv.weight, self.bias, out,
            batch_size, input_channels, output_channels,
            sequence_length, pool_length, kernel_size,
        )
        return out
