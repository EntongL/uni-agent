import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, max_value, log_base, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.maximum(x, max_value)
    y = tl.log2(x / log_base)
    tl.store(out_ptr + offs, y, mask=mask)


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
        out_c = out.view(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _max_log2_kernel[grid](
            x_c, out_c, self.max_value, self.log_base, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
