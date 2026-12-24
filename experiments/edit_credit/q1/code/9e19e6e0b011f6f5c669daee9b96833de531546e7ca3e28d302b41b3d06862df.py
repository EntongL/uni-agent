import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_and_cos_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    n_programs = tl.num_programs(0)
    for tile in range(pid, n_elements, n_programs * BLOCK_SIZE):
        offsets = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
        gt = (x > 0).to(tl.float32)
        lt = (x < 1).to(tl.float32)
        cond = gt * lt
        y = cond * tl.cos(x)
        tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK_SIZE = 1024
        grid = (256,)
        _logical_and_cos_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
