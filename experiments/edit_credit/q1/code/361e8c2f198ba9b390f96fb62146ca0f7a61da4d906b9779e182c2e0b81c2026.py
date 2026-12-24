import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(x_ptr, out_ptr, fill_value, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for off in range(0, N, nprog * BLOCK):
        idx = off + pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(x_ptr + idx, mask=mask)
        result = tl.where(vals == 0, tl.full([BLOCK], fill_value, dtype=vals.dtype), vals)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 1024
        grid = (256,)
        _masked_fill_kernel[grid](x, out, self.fill_value, N, BLOCK=BLOCK)
        return out
