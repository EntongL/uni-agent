import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_relu_kernel(x_ptr, out_ptr, in_channels, seq_length,
                     BLOCK_C: tl.constexpr, BLOCK_S: tl.constexpr):
    pid = tl.program_id(0)
    half = in_channels // 2
    # x layout: (batch, in_channels, seq_length)
    # GLU(dim=1): split channels in half, out = first * sigmoid(second)
    # then relu
    # We process one batch element per program.
    batch = pid
    for c0 in range(0, half, BLOCK_C):
        for s0 in range(0, seq_length, BLOCK_S):
            c_off = c0 + tl.arange(0, BLOCK_C)
            s_off = s0 + tl.arange(0, BLOCK_S)
            c_mask = c_off < half
            s_mask = s_off < seq_length
            mask = c_mask[:, None] & s_mask[None, :]
            base = batch * in_channels * seq_length
            a = tl.load(x_ptr + base + c_off[:, None] * seq_length + s_off[None, :],
                        mask=mask, other=0.0)
            b = tl.load(x_ptr + base + (c_off[:, None] + half) * seq_length + s_off[None, :],
                        mask=mask, other=0.0)
            result = a * tl.sigmoid(b)
            result = tl.maximum(result, 0.0)
            tl.store(out_ptr + base // 2 + c_off[:, None] * seq_length + s_off[None, :],
                     result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x):
        batch, in_channels, seq_length = x.shape
        out = torch.empty((batch, in_channels // 2, seq_length),
                          device=x.device, dtype=x.dtype)
        BLOCK_C = 32
        BLOCK_S = 32
        grid = (batch,)
        _glu_relu_kernel[grid](x, out, in_channels, seq_length,
                               BLOCK_C=BLOCK_C, BLOCK_S=BLOCK_S)
        return out
