import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_relu_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    block_start = pid * BLOCK_SIZE
    for off in tl.range(block_start, n_elements, num_programs * BLOCK_SIZE):
        mask = off < n_elements
        x = tl.load(x_ptr + off, mask=mask)
        y = tl.maximum(tl.abs(x), 0.0)
        tl.store(y_ptr + off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        _abs_relu_kernel[(256,)](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
