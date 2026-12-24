import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_cos_kernel(x_ptr, out_ptr, n_elements, comparison_value, cos_scaling_factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        y = (x > comparison_value).to(x_ptr.dtype.element_ty)
        y = tl.cos(y * cos_scaling_factor)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, comparison_value, cos_scaling_factor):
        super().__init__()
        self.comparison_value = comparison_value
        self.cos_scaling_factor = cos_scaling_factor

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK = 4096
        grid = (256,)
        _gt_cos_kernel[grid](x, out, n_elements, self.comparison_value, self.cos_scaling_factor, BLOCK=BLOCK)
        return out
