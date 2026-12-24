import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_cos_kernel(X, Out, comparison_value, cos_scaling_factor, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = numel
    # each program strides through tiles
    for base in range(pid * BLOCK, total, num_progs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(X + offs, mask=mask)
        y = tl.where(x > comparison_value, 1.0, 0.0)
        y = tl.cos(y * cos_scaling_factor)
        tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, comparison_value, cos_scaling_factor):
        super().__init__()
        self.comparison_value = comparison_value
        self.cos_scaling_factor = cos_scaling_factor

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        numel = x.numel()
        BLOCK = 4096
        grid = (256,)
        _gt_cos_kernel[grid](x, out, self.comparison_value, self.cos_scaling_factor, numel, BLOCK=BLOCK)
        return out
