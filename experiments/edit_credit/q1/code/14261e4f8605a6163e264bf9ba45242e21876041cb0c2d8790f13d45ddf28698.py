import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_relu_kernel(
    x_ptr, out_ptr,
    total_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # total_elements = batch * half_channels * seq_length
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements
    # x is [batch, in_channels, seq_length], in_channels = 2 * half_channels
    # out is [batch, half_channels, seq_length]
    # For output index (b, h, s):
    #   a is at x[b, h, s] = (b * in_channels + h) * seq_length + s
    #   b_val is at x[b, h + half_channels, s] = (b * in_channels + h + half_channels) * seq_length + s
    # We need to figure out in_channels and seq_length from total_elements
    # total_elements = batch * half_channels * seq_length
    # Let's pass these as separate params instead
    pass


@triton.jit
def _glu_relu_kernel2(
    x_ptr, out_ptr,
    batch_size, half_channels, seq_length,
    BLOCK_SIZE: tl.constexpr,
):
    # total output elements = batch_size * half_channels * seq_length
    total = batch_size * half_channels * seq_length
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    # decompose linear index into (b, h, s)
    s = offs % seq_length
    h = (offs // seq_length) % half_channels
    b = offs // (seq_length * half_channels)
    # a is at x[b, h, s]
    a_idx = (b * (2 * half_channels) + h) * seq_length + s
    # b_val is at x[b, h + half_channels, s]
    b_idx = (b * (2 * half_channels) + h + half_channels) * seq_length + s
    a = tl.load(x_ptr + a_idx, mask=mask, other=0)
    b_val = tl.load(x_ptr + b_idx, mask=mask, other=0)
    result = tl.maximum(a * b_val, 0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.half_channels = in_channels // 2

    def forward(self, x):
        batch_size, in_channels, seq_length = x.shape
        out = torch.empty(batch_size, self.half_channels, seq_length, device=x.device, dtype=x.dtype)
        total = batch_size * self.half_channels * seq_length
        BLOCK_SIZE = 4096
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _glu_relu_kernel2[grid](x, out, batch_size, self.half_channels, seq_length, BLOCK_SIZE=BLOCK_SIZE)
        return out
