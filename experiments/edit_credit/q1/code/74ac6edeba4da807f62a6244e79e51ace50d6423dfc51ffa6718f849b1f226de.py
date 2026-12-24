import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(x_ptr, out_ptr, n_elements, fill_value,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    stride = num_progs * BLOCK
    start = pid * BLOCK
    while start < n_elements:
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
        result = tl.where(vals == 0, fill_value, vals)
        tl.store(out_ptr + offs, result, mask=mask)
        start += stride


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _masked_fill_kernel[grid](
            x, out, n_elements, self.fill_value, BLOCK=BLOCK
        )
        return out
