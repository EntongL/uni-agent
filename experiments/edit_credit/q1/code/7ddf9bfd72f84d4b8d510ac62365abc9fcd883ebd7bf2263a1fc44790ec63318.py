import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Y, max_value, log_base, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    x = tl.maximum(x, max_value)
    x = x / log_base
    y = tl.log2(x)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_value, log_base):
        super().__init__()
        self.input_size = input_size
        self.max_value = float(max_value)
        self.log_base = float(log_base)

    def forward(self, x):
        total = x.numel()
        x_flat = x.reshape(-1)
        y = torch.empty_like(x_flat)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _max_log2_kernel[grid](x_flat, y, self.max_value, self.log_base, total, BLOCK_SIZE=BLOCK_SIZE)
        return y.reshape(x.shape)
