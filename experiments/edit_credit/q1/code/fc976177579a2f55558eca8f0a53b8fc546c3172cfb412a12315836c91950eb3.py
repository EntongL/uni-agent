import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_log2_kernel(X, Out, n_elements, max_value, log_base, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    for i in range(0, 16):
        offs = base + i * BLOCK_SIZE
        mask = offs < n_elements
        x = tl.load(X + offs, mask=mask)
        y = tl.where(x > max_value, x, max_value)
        z = y / log_base
        r = tl.log2(z)
        tl.store(Out + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_value, log_base):
        super().__init__()
        self.input_size = input_size
        self.max_value = float(max_value)
        self.log_base = float(log_base)

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _maximum_log2_kernel[grid](x, out, n, self.max_value, self.log_base, BLOCK_SIZE=BLOCK_SIZE)
        return out
