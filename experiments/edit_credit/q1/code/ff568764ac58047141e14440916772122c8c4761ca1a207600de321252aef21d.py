import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_log2_kernel(X, OUT, N, max_value, log_base, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xm = tl.maximum(x, max_value)
    y = xm / log_base
    out = tl.log2(y)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_value, log_base):
        super().__init__()
        self.input_size = input_size
        self.max_value = max_value
        self.log_base = log_base

    def forward(self, x):
        x_flat = x.reshape(-1)
        n = x_flat.numel()
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _maximum_log2_kernel[grid](x_flat, out, n, self.max_value, self.log_base, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x.shape)
