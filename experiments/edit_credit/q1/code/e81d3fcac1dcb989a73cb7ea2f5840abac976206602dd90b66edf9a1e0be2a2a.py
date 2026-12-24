import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_and_cos_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for offset in range(pid * BLOCK_SIZE, n_elements, num_programs * BLOCK_SIZE):
        block = offset + tl.arange(0, BLOCK_SIZE)
        mask = block < n_elements
        x = tl.load(x_ptr + block, mask=mask)
        cond = (x > 0) & (x < 1)
        y = tl.where(cond, 1.0, 0.0).to(tl.float32)
        y = tl.cos(y)
        tl.store(out_ptr + block, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.view(-1, *self.input_shape)
        n = x.numel()
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK_SIZE = 1024
        grid = (256,)
        _logical_and_cos_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
