import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_avgpool1d_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    channels,
    width,
    kernel_size,
    stride,
    padding,
    div_factor,
    out_width,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)

    # each program handles a tile of (channel, out_width) positions
    n_out_per_channel = out_width
    total_out = channels * n_out_per_channel

    # map program to a block of out positions
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_out
    channel = offs // n_out_per_channel
    ow = offs % n_out_per_channel

    # input start position for this output
    in_start = ow * stride - padding

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(kernel_size):
        pos = in_start + k
        pmask = mask & (pos >= 0) & (pos < width)
        # input index: (batch, channel, pos) -> batch * channels * width
        # but we need per-batch; handle batches via inner loop over batch handled by
        # treating channel dim only and looping batch. Instead, we process all batches
        # by including batch in total. We'll do batch loop below.
        pass

    # NOTE: this single-pass approach ignores batch; handled by grid over batch*channel*out_width
    pass


@triton.jit
def _sin_avgpool1d_kernel2(
    x_ptr,
    out_ptr,
    batch_size,
    channels,
    width,
    kernel_size,
    stride,
    padding,
    div_factor,
    out_width,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)

    n_out_per_channel = out_width
    total_out = batch_size * channels * n_out_per_channel

    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_out
    batch = offs // (channels * n_out_per_channel)
    rem = offs % (channels * n_out_per_channel)
    channel = rem // n_out_per_channel
    ow = rem % n_out_per_channel

    in_start = ow * stride - padding

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(16):
        if k < kernel_size:
            pos = in_start + k
            pmask = mask & (pos >= 0) & (pos < width)
            # flat index: ((batch * channels) + channel) * width + pos
            idx = (batch * channels + channel) * width + pos
            val = tl.load(x_ptr + idx, mask=pmask, other=0.0)
            val = tl.sin(val)
            acc += tl.where(pmask, val, 0.0)

    # AvgPool1d with count_include_pad=False: divide by number of valid elements
    valid = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(16):
        if k < kernel_size:
            pos = in_start + k
            pmask = mask & (pos >= 0) & (pos < width)
            valid += tl.where(pmask, 1.0, 0.0)
    valid = tl.where(valid > 0, valid, 1.0)

    result = acc / valid / div_factor
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, kernel_size, stride, padding, div_factor):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.div_factor = div_factor

    def forward(self, x):
        batch_size, channels, width = x.shape
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1
        out = torch.empty((batch_size, channels, out_width), device=x.device, dtype=x.dtype)

        BLOCK = 128
        total_out = batch_size * channels * out_width
        grid = (triton.cdiv(total_out, BLOCK),)

        _sin_avgpool1d_kernel2[grid](
            x,
            out,
            batch_size,
            channels,
            width,
            self.kernel_size,
            self.stride,
            self.padding,
            self.div_factor,
            out_width,
            BLOCK=BLOCK,
        )
        return out
