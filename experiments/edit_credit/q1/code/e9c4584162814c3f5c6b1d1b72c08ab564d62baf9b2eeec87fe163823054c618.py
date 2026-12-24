import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_bias_kernel(
    x_ptr, bias_ptr, out_ptr,
    out_channels, out_len,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // out_channels
    oc = pid % out_channels
    for o in range(out_len):
        val = tl.load(x_ptr + (b * out_channels + oc) * out_len + o)
        bv = tl.load(bias_ptr + oc)
        tl.store(out_ptr + (b * out_channels + oc) * out_len + o, val + bv)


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

        # AdaptiveAvgPool1d
        pooled = self.pool(x)

        # Conv1d (includes conv.bias)
        conv_out = self.conv(pooled)

        # Add extra bias via Triton kernel
        out = torch.empty((batch, out_channels, out_len), device=x.device, dtype=x.dtype)
        grid = (batch * out_channels,)
        _add_bias_kernel[grid](
            conv_out, self.bias, out,
            out_channels, out_len,
            BLOCK=1,
        )

        return out
