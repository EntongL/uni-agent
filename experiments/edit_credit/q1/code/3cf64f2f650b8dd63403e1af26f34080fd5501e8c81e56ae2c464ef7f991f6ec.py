import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Out, N, max_value, log_base, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.maximum(x, max_value)
    y = tl.log2(x / log_base)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_value, log_base):
        super().__init__()
        self.input_size = input_size
        self.max_value = max_value
        self.log_base = log_base

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.contiguous().view(-1)
        out = torch.empty_like(x2)
        N = x2.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _max_log2_kernel[grid](x2, out, N, self.max_value, self.log_base, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(orig_shape)
