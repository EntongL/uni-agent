import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_conv_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch_size, input_channels, output_channels,
    sequence_length, pool_length, kernel_size,
    BLOCK_SEQ: tl.constexpr,
):
    # Each program handles one (batch, output_channel) pair
    b = tl.program_id(0)
    oc = tl.program_id(1)

    # Step 1: AdaptiveAvgPool1d - pool from sequence_length to pool_length
    # For each output position j in [0, pool_length):
    #   start = j * sequence_length // pool_length
    #   end = (j + 1) * sequence_length // pool_length
    #   pooled[j] = mean(x[start:end])
    # We compute the pooled values on the fly for the conv.

    # Conv1d: output[i] = sum_ic sum_k weight[oc, ic, k] * pooled[i + k] + bias[oc]
    # Output length = pool_length (since kernel_size=3, no padding, same as input pool_length)
    # Actually Conv1d output length = pool_length - kernel_size + 1 = 5 - 3 + 1 = 3

    out_len = pool_length - kernel_size + 1

    for i in range(out_len):
        acc = tl.zeros((input_channels,), dtype=tl.float32)
        for k in range(kernel_size):
            # pooled index = i + k
            pidx = i + k
            start = pidx * sequence_length // pool_length
            end = (pidx + 1) * sequence_length // pool_length
            # Compute mean of x[b, :, start:end]
            # Load the slice and average
            seq_offsets = tl.arange(0, BLOCK_SEQ)
            mask = seq_offsets < (end - start)
            # x is (batch, input_channels, sequence_length)
            # We need x[b, ic, start + seq_offsets] for each ic
            vals = tl.load(
                x_ptr + b * input_channels * sequence_length
                + tl.arange(0, input_channels) * sequence_length
                + (start + seq_offsets)[None, :],
                mask=mask[None, :],
                other=0.0,
            )
            pooled_val = tl.sum(vals, axis=1) / (end - start)
            # Load weight[oc, ic, k]
            w = tl.load(weight_ptr + oc * input_channels * kernel_size
                        + tl.arange(0, input_channels) * kernel_size + k)
            acc += pooled_val * w
        result = tl.sum(acc)
        bias_val = tl.load(bias_ptr + oc)
        tl.store(out_ptr + b * output_channels * out_len + oc * out_len + i,
                 result + bias_val)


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
        grid = (batch_size, output_channels)
        _pool_conv_kernel[grid](
            x, weight, bias, out,
            batch_size, input_channels, output_channels,
            sequence_length, pool_length, kernel_size,
            BLOCK_SEQ=BLOCK_SEQ,
        )
        return out
