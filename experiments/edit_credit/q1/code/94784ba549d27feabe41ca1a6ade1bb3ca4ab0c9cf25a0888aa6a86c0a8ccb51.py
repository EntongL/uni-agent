import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_log2_kernel(X, OUT, max_value, log_base, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask)
    m = tl.maximum(x, max_value)
    y = tl.log2(m / log_base)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_value, log_base):
        super().__init__()
        self.input_size = input_size
        self.max_value = float(max_value)
        self.log_base = float(log_base)

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _maximum_log2_kernel[grid](x, out, self.max_value, self.log_base, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
