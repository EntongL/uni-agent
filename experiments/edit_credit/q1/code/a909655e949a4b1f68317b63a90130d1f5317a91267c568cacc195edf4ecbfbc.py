import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_sub_kernel(x_ptr, out_ptr, numel, min_value, max_value, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    step = num_progs * BLOCK
    base = pid * BLOCK
    while base < numel:
        offs = base + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.minimum(tl.maximum(x, min_value), max_value) - min_value
        tl.store(out_ptr + offs, y, mask=mask)
        base += step


class ModelNew(nn.Module):
    def __init__(self, min_value, max_value):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        grid = (256,)
        _clamp_sub_kernel[grid](
            x, out, numel, self.min_value, self.max_value, BLOCK=1024,
            num_warps=4,
        )
        return out
