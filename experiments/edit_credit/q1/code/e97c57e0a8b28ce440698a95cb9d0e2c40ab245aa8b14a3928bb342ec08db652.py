import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_bias_kernel(
    pooled_ptr, weight_ptr, conv_bias_ptr, extra_bias_ptr, out_ptr,
    batch_size, in_ch, out_ch, pool_len, ksize,
):
    # grid: (batch, out_ch)
    b = tl.program_id(0)
    oc = tl.program_id(1)
    out_len = pool_len - ksize + 1
    for j in range(out_len):
        acc = 0.0
        for c in range(in_ch):
            for k in range(ksize):
                pv = tl.load(pooled_ptr + (b * in_ch + c) * pool_len + (j + k))
                w = tl.load(weight_ptr + (oc * in_ch + c) * ksize + k)
                acc += w * pv
        cb = tl.load(conv_bias_ptr + oc)
        eb = tl.load(extra_bias_ptr + oc)
        tl.store(out_ptr + (b * out_ch + oc) * out_len + j, acc + cb + eb)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size, pool_length, bias_shape):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(pool_length)
        self.conv = nn.Conv1d(input_channels, output_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size = x.shape[0]
        in_ch = x.shape[1]
        out_ch = self.conv.out_channels
        pool_len = self.pool.output_size
        ksize = self.conv.kernel_size[0]
        out_len = pool_len - ksize + 1

        # Use torch for the pool (well-tested, avoids boundary issues)
        pooled = self.pool(x)

        out = torch.empty((batch_size, out_ch, out_len), device=x.device, dtype=x.dtype)
        grid = (batch_size, out_ch)
        _conv1d_bias_kernel[grid](
            pooled, self.conv.weight, self.conv.bias, self.bias, out,
            batch_size, in_ch, out_ch, pool_len, ksize,
        )
        return out
