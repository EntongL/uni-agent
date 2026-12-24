import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_masked_fill_cat_kernel(x_ptr, out_ptr, total, fill_value,
                                  BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # distribute contiguous chunks
    per = total // num_progs
    rem = total % num_progs
    # programs [0, rem) get per+1, rest get per
    if pid < rem:
        start = pid * (per + 1)
        length = per + 1
    else:
        start = rem * (per + 1) + (pid - rem) * per
        length = per
    end = start + length
    for off in range(start, end, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < end
        val = tl.load(x_ptr + idx, mask=mask, other=0.0)
        result = tl.where(val == 0, fill_value, val)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        grid = (256,)
        _split_masked_fill_cat_kernel[grid](
            x, out, total, self.fill_value,
            BLOCK=4096,
        )
        return out
