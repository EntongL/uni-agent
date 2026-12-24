import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool1d_kernel(
    x_ptr, out_ptr,
    batch, channels, width, output_size,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, channel, output_index)
    out_idx = pid % output_size
    bc = pid // output_size
    ch = bc % channels
    b = bc // channels

    # adaptive avg pool1d: input width -> output_size
    # output[i] = mean of x[ start : end ]
    # start = i * width // output_size
    # end = (i + 1) * width // output_size
    start = out_idx * width // output_size
    end = (out_idx + 1) * width // output_size

    base = x_ptr + (b * channels + ch) * width
    total = tl.zeros([BLOCK_W], dtype=x_ptr.dtype.element_ty)
    count = 0
    for off in range(0, end - start, BLOCK_W):
        idx = off + tl.arange(0, BLOCK_W)
        mask = idx < (end - start)
        vals = tl.load(base + start + idx, mask=mask, other=0.0)
        total += vals
        count += tl.sum(mask.to(x_ptr.dtype.element_ty))
    result = total / count
    tl.store(out_ptr + (b * channels + ch) * output_size + out_idx,
             tl.sum(result))


@triton.jit
def _stack_kernel(
    pooled_ptr, out_ptr,
    batch, channels, output_size,
    BLOCK: tl.constexpr,
):
    # out has shape (2, batch, channels, output_size)
    # out[0] = pooled, out[1] = pooled
    pid = tl.program_id(0)
    total_elems = batch * channels * output_size
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_elems
    vals = tl.load(pooled_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, vals, mask=mask)
    tl.store(out_ptr + total_elems + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, output_size):
        super().__init__()
        self.in_channels = in_channels
        self.output_size = output_size

    def forward(self, x):
        batch, channels, width = x.shape
        output_size = self.output_size
        device = x.device
        dtype = x.dtype

        pooled = torch.empty((batch, channels, output_size), device=device, dtype=dtype)
        out = torch.empty((2, batch, channels, output_size), device=device, dtype=dtype)

        grid_pool = (batch * channels * output_size,)
        _adaptive_avg_pool1d_kernel[grid_pool](
            x, pooled,
            batch, channels, width, output_size,
            BLOCK_W=32,
        )

        total_elems = batch * channels * output_size
        BLOCK = 256
        grid_stack = ((total_elems + BLOCK - 1) // BLOCK,)
        _stack_kernel[grid_stack](
            pooled, out,
            batch, channels, output_size,
            BLOCK=BLOCK,
        )
        return out
