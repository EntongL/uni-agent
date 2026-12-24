import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_bias_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, extra_bias_ptr, out_ptr,
    in_channels, out_channels, pool_len, kernel_size,
):
    pid = tl.program_id(0)
    b = pid // out_channels
    oc = pid % out_channels
    out_len = pool_len - kernel_size + 1
    for o in range(out_len):
        acc = 0.0
        for ic in range(in_channels):
            for k in range(kernel_size):
                val = tl.load(x_ptr + (b * in_channels + ic) * pool_len + (o + k))
                w = tl.load(weight_ptr + oc * in_channels * kernel_size + ic * kernel_size + k)
                acc += val * w
        cb = tl.load(conv_bias_ptr + oc)
        eb = tl.load(extra_bias_ptr + oc)
        tl.store(out_ptr + (b * out_channels + oc) * out_len + o, acc + cb + eb)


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
        out_len = pool_len - kernel_size + 1

        # Use PyTorch for adaptive avg pool (standard operation)
        pooled = self.pool(x)

        # Use Triton kernel for conv1d + bias
        out = torch.empty((batch, out_channels, out_len), device=x.device, dtype=x.dtype)
        grid = (batch * out_channels,)
        _conv1d_bias_kernel[grid](
            pooled, self.conv.weight, self.conv.bias, self.bias, out,
            in_channels, out_channels, pool_len, kernel_size,
        )

        return out
