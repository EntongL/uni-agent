import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_cos_kernel(x_ptr, out_ptr, n_elements, comparison_value, cos_scaling_factor):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = tl.cdiv(n_elements, 4096)
    for i in range(pid, total, num_progs):
        off = i * 4096 + tl.arange(0, 4096)
        mask = off < n_elements
        x = tl.load(x_ptr + off, mask=mask)
        result = tl.cos(tl.where(x > comparison_value, 1.0, 0.0) * cos_scaling_factor)
        tl.store(out_ptr + off, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, comparison_value, cos_scaling_factor):
        super().__init__()
        self.comparison_value = comparison_value
        self.cos_scaling_factor = cos_scaling_factor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        _gt_cos_kernel[(256,)](x, out, n_elements, self.comparison_value, self.cos_scaling_factor)
        return out
