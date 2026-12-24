import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_log2_kernel(X, Out, N, max_value, log_base, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xm = tl.maximum(x, max_value)
    r = xm / log_base
    y = tl.log2(r)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_value, log_base):
        super().__init__()
        self.input_size = input_size
        self.max_value = max_value
        self.log_base = log_base

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        x_c = x.contiguous()
        out_c = out.contiguous()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _maximum_log2_kernel[grid](
            x_c, out_c, N,
            float(self.max_value), float(self.log_base),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
