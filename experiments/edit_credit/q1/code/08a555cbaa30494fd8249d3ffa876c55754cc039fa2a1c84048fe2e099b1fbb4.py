import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(x_ptr, out_ptr, n_blocks, fill_value, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for block_idx in range(pid, n_blocks, num_progs):
        offs = block_idx * BLOCK + tl.arange(0, BLOCK)
        vals = tl.load(x_ptr + offs)
        result = tl.where(vals == 0, fill_value, vals)
        tl.store(out_ptr + offs, result)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        n_blocks = (n_elements + BLOCK - 1) // BLOCK
        grid = (256,)
        _masked_fill_kernel[grid](
            x, out, n_blocks, self.fill_value, BLOCK=BLOCK,
            num_warps=4,
        )
        return out
