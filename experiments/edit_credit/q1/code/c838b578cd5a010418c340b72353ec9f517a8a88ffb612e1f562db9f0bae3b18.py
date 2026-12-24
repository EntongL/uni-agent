import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_where_kernel(x_ptr, out_ptr, n_elements, div_value, where_threshold, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = x / div_value
        result = tl.where(y > where_threshold, y, 0.0)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, div_value, where_threshold):
        super().__init__()
        self.div_value = div_value
        self.where_threshold = where_threshold

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _div_where_kernel[grid](
            x, out, n_elements, self.div_value, self.where_threshold,
            BLOCK=BLOCK,
        )
        return out
