import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_conv_bias_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, extra_bias_ptr, out_ptr,
    in_channels, out_channels, in_len, pool_len, kernel_size,
):
    pid = tl.program_id(0)
    b = pid // out_channels
    oc = pid % out_channels

    out_len = pool_len - kernel_size + 1

    # PyTorch AdaptiveAvgPool1d formula:
    # block_size = in_len // pool_len
    # num_blocks = in_len % pool_len
    # First num_blocks outputs get (block_size+1) elements, rest get block_size
    block_size = in_len // pool_len
    num_blocks = in_len % pool_len

    for o in range(out_len):
        acc = tl.zeros((1,), dtype=tl.float64)
        for ic in range(in_channels):
            for k in range(kernel_size):
                idx = o + k
                if idx < num_blocks:
                    pstart = idx * (block_size + 1)
                    pcount = block_size + 1
                else:
                    pstart = num_blocks * (block_size + 1) + (idx - num_blocks) * block_size
                    pcount = block_size
                psum = tl.zeros((1,), dtype=tl.float64)
                for s in range(pstart, pstart + pcount):
                    psum += tl.load(x_ptr + (b * in_channels + ic) * in_len + s).to(tl.float64)
                pval = psum / pcount.to(tl.float64)
                w = tl.load(weight_ptr + oc * in_channels * kernel_size + ic * kernel_size + k).to(tl.float64)
                acc += pval * w
        cb = tl.load(conv_bias_ptr + oc).to(tl.float64)
        eb = tl.load(extra_bias_ptr + oc).to(tl.float64)
        result = (acc + cb + eb).to(tl.float32)
        tl.store(out_ptr + (b * out_channels + oc) * out_len + o, result)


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

        out = torch.empty((batch, out_channels, out_len), device=x.device, dtype=x.dtype)
        grid = (batch * out_channels,)
        _pool_conv_bias_kernel[grid](
            x, self.conv.weight, self.conv.bias, self.bias, out,
            in_channels, out_channels, in_len, pool_len, kernel_size,
        )

        return out
