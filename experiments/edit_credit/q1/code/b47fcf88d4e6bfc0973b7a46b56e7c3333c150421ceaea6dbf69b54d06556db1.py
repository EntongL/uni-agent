import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Out, MAX_VALUE, LOG_BASE, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.maximum(x, MAX_VALUE)
    r = x / LOG_BASE
    r = tl.log2(r)
    tl.store(Out + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_value, log_base):
        super().__init__()
        self.input_size = input_size
        self.max_value = float(max_value)
        self.log_base = float(log_base)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _max_log2_kernel[grid](x, out, self.max_value, self.log_base, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
