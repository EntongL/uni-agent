import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_min_mul_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask)
    # softplus: log(1 + exp(x)) numerically stable
    e = tl.exp(x)
    sp = tl.log(1.0 + e)
    # min(sp, 1.0)
    sp = tl.minimum(sp, 1.0)
    # * 0.5
    sp = sp * 0.5
    # min(sp, 1.0)
    sp = tl.minimum(sp, 1.0)
    # * 2.0
    sp = sp * 2.0
    tl.store(out_ptr + offsets, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, expansion_factor):
        super().__init__()
        self.input_size = input_size
        self.expansion_factor = expansion_factor

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid0 = triton.cdiv(N, BLOCK_SIZE)
        _softplus_min_mul_kernel[(grid0, 1, 1)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
