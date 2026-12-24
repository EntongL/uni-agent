import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool_1d_kernel(
    x_ptr, pooled_ptr,
    input_channels, sequence_length, pool_length,
    BLOCK_SEQ: tl.constexpr,
    BLOCK_IC: tl.constexpr,
):
    # Each program handles one (batch, pool_output_index) pair
    b = tl.program_id(0)
    pidx = tl.program_id(1)

    start = pidx * sequence_length // pool_length
    end = (pidx + 1) * sequence_length // pool_length
    length = end - start

    seq_offsets = tl.arange(0, BLOCK_SEQ)
    mask = seq_offsets < length
    ic_offsets = tl.arange(0, BLOCK_IC)
    ic_mask = ic_offsets < input_channels

    vals = tl.load(
        x_ptr + b * input_channels * sequence_length
        + ic_offsets[:, None] * sequence_length
        + (start + seq_offsets)[None, :],
        mask=ic_mask[:, None] & mask[None, :],
        other=0.0,
    )
    result = tl.sum(vals, axis=1) / tl.cast(length, tl.float32)
    tl.store(
        pooled_ptr + b * input_channels * pool_length
        + ic_offsets * pool_length + pidx,
        result,
        mask=ic_mask,
    )


@triton.jit
def _conv1d_kernel(
    pooled_ptr, weight_ptr, conv_bias_ptr, extra_bias_ptr, out_ptr,
    input_channels, output_channels, pool_length, kernel_size,
    BLOCK_IC: tl.constexpr,
):
    # Each program handles one (batch, output_channel, output_position)
    b = tl.program_id(0)
    oc = tl.program_id(1)
    i = tl.program_id(2)

    out_len = pool_length - kernel_size + 1
    if i >= out_len:
        return

    ic_offsets = tl.arange(0, BLOCK_IC)
    ic_mask = ic_offsets < input_channels

    acc = tl.zeros((BLOCK_IC,), dtype=tl.float32)
    for k in range(kernel_size):
        pidx = i + k
        pooled_vals = tl.load(
            pooled_ptr + b * input_channels * pool_length
            + ic_offsets * pool_length + pidx,
            mask=ic_mask, other=0.0,
        )
        w = tl.load(
            weight_ptr + oc * input_channels * kernel_size
            + ic_offsets * kernel_size + k,
            mask=ic_mask, other=0.0,
        )
        acc += pooled_vals * w

    result = tl.sum(acc)
    cb = tl.load(conv_bias_ptr + oc)
    eb = tl.load(extra_bias_ptr + oc)
    tl.store(
        out_ptr + b * output_channels * out_len + oc * out_len + i,
        result + cb + eb,
    )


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

        pooled = torch.empty((batch_size, input_channels, pool_length),
                             device=x.device, dtype=x.dtype)
        out = torch.empty((batch_size, output_channels, out_len),
                          device=x.device, dtype=x.dtype)

        BLOCK_SEQ = 64
        BLOCK_IC = 4

        grid_pool = (batch_size, pool_length)
        _adaptive_avg_pool_1d_kernel[grid_pool](
            x, pooled,
            input_channels, sequence_length, pool_length,
            BLOCK_SEQ=BLOCK_SEQ,
            BLOCK_IC=BLOCK_IC,
        )

        grid_conv = (batch_size, output_channels, out_len)
        _conv1d_kernel[grid_conv](
            pooled, weight, conv_bias, bias, out,
            input_channels, output_channels, pool_length, kernel_size,
            BLOCK_IC=BLOCK_IC,
        )
        return out
