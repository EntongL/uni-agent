import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_cos_kernel(X, Out, comparison_value, cos_scaling_factor, n_elements, num_tiles):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = n_elements
    # loop tiles
    for i in range(0, num_tiles):
        idx = pid + i * num_progs
        offs = idx * 1024 + tl.arange(0, 1024)
        mask = offs < total
        x = tl.load(X + offs, mask=mask)
        y = (x > comparison_value).to(tl.float32)
        out = tl.cos(y * cos_scaling_factor)
        tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, comparison_value, cos_scaling_factor):
        super().__init__()
        self.comparison_value = comparison_value
        self.cos_scaling_factor = cos_scaling_factor

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        num_tiles = (n_elements + 1023) // 1024
        grid = (256,)
        _gt_cos_kernel[grid](x, out, self.comparison_value,
                             self.cos_scaling_factor, n_elements, num_tiles)
        return out
