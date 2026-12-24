import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool1d_mul_kernel(x_ptr, out_ptr, seq_len, multiplier,
                          BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    channel = tl.program_id(1)
    out_len = seq_len // 2
    base = (batch * tl.num_programs(1) + channel) * seq_len
    for o in range(0, out_len, BLOCK):
        offs = o + tl.arange(0, BLOCK)
        mask = offs < out_len
        a = tl.load(x_ptr + base + 2 * offs, mask=mask, other=float('-inf'))
        b = tl.load(x_ptr + base + 2 * offs + 1, mask=mask, other=float('-inf'))
        m = tl.maximum(a, b)
        tl.store(out_ptr + (batch * tl.num_programs(1) + channel) * out_len + offs,
                 m * multiplier, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, multiplier):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x):
        batch, channels, seq_len = x.shape
        out = torch.empty((batch, channels, seq_len // 2), device=x.device, dtype=x.dtype)
        grid = (batch, channels)
        _maxpool1d_mul_kernel[grid](x, out, seq_len, self.multiplier, BLOCK=64)
        return out
