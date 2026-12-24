import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_min_kernel(x_ptr, y_ptr, out_ptr, total_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = total_elements
    # each program handles a contiguous chunk
    chunk_size = (total + num_progs - 1) // num_progs
    start = pid * chunk_size
    end = tl.minimum(start + chunk_size, total)
    for i in range(start, end, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < end
        xv = tl.load(x_ptr + offs, mask=mask)
        yv = tl.load(y_ptr + offs, mask=mask)
        result = tl.minimum(tl.acos(xv), yv)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = 4096
        grid = (256,)
        _acos_min_kernel[grid](x, y, out, total, BLOCK=BLOCK)
        return out
