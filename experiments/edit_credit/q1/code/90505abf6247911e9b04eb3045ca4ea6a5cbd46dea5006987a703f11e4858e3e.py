import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_conv_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, extra_bias_ptr, out_ptr,
    batch_size, input_channels, output_channels,
    sequence_length, pool_length, kernel_size,
    BLOCK_SEQ: tl.constexpr,
    BLOCK_IC: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)

    out_len = pool_length - kernel_size + 1

    for i in range(out_len):
        acc = tl.zeros((BLOCK_IC,), dtype=tl.float32)
        for k in range(kernel_size):
            pidx = i + k
            start = pidx * sequence_length // pool_length
            end = (pidx + 1) * sequence_length // pool_length
            seq_offsets = tl.arange(0, BLOCK_SEQ)
            mask = seq_offsets < (end - start)
            ic_offsets = tl.arange(0, BLOCK_IC)
            ic_mask = ic_offsets < input_channels
            vals = tl.load(
                x_ptr + b * input_channels * sequence_length
                + ic_offsets[:, None] * sequence_length
                + (start + seq_offsets)[None, :],
                mask=ic_mask[:, None] & mask[None, :],
                other=0.0,
            )
            pooled_val = tl.sum(vals, axis=1) / (end - start)
            w = tl.load(weight_ptr + oc * input_channels * kernel_size
                        + ic_offsets * kernel_size + k,
                        mask=ic_mask, other=0.0)
            acc += pooled_val * w
        result = tl.sum(acc)
        conv_bias_val = tl.load(conv_bias_ptr + oc)
        extra_bias_val = tl.load(extra_bias_ptr + oc)
        tl.store(out_ptr + b * output_channels * out_len + oc * out_len + i,
                 result + conv_bias_val + extra_bias_val)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size, pool_length, bias_shape):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.kernel_size = kernel_size
        self.pool_length = pool_length
        self.conv = nn.Conv1d(input_channels, output_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        weight = self.conv.weight
        conv_bias = self.conv.bias
        bias = self.bias
        batch_size = x.shape[0]
        input_channels = self.input_channels
        output_channels = self.output_channels
        sequence_length = x.shape[2]
        pool_length = self.pool_length
        kernel_size = self.kernel_size
        out_len = pool_length - kernel_size + 1

        out = torch.empty((batch_size, output_channels, out_len),
                          device=x.device, dtype=x.dtype)

        BLOCK_SEQ = 64
        BLOCK_IC = 4
        grid = (batch_size, output_channels)
        _pool_conv_kernel[grid](
            x, weight, conv_bias, bias, out,
            batch_size, input_channels, output_channels,
            sequence_length, pool_length, kernel_size,
            BLOCK_SEQ=BLOCK_SEQ,
            BLOCK_IC=BLOCK_IC,
        )
        return out
