import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_sqrt_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    start = tl.program_id(0) * BLOCK_SIZE
    step = tl.num_programs(0) * BLOCK_SIZE
    for base in tl.range(start, n_elements, step):
        offsets = base + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        s = tl.sigmoid(x)
        r = tl.sqrt(s)
        tl.store(out_ptr + offsets, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = 256
        _sigmoid_sqrt_kernel[(grid,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
