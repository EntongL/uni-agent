import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(x_ptr, out_ptr, total_elements, fill_value, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    stride = num_progs * BLOCK
    for base in range(pid * BLOCK, total_elements, stride):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total_elements
        vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
        result = tl.where(vals == 0, fill_value, vals)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK = 4096
        grid = (256,)
        _masked_fill_kernel[grid](
            x, out, total_elements, self.fill_value, BLOCK=BLOCK,
            num_warps=8,
        )
        return out
