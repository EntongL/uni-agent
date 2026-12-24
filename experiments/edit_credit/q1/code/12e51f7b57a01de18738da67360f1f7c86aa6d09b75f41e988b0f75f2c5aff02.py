import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_blocks = tl.num_programs(0)
    for start in range(pid * BLOCK_SIZE, n_elements, num_blocks * BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        tl.store(y_ptr + offsets, x * x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.gelu = nn.GELU()

    def forward(self, x):
        n = x.numel()
        sq = torch.empty_like(x)
        BLOCK_SIZE = 128
        _pow_kernel[(256,)](x, sq, n, BLOCK_SIZE=BLOCK_SIZE)
        return self.gelu(sq)
