import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_mul2_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = tl.cdiv(n_elements, BLOCK_SIZE)
    for i in range(pid, total, num_progs):
        off = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = off < n_elements
        x = tl.load(x_ptr + off, mask=mask)
        y = tl.math.tanh(x) * 2
        tl.store(out_ptr + off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _tanh_mul2_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
