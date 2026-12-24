import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_cos_kernel(X, Out, N, comparison_value, cos_scaling_factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for off in range(pid * BLOCK, N, num * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        m = (x > comparison_value).to(x.dtype)
        y = tl.cos(m * cos_scaling_factor)
        tl.store(Out + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, comparison_value, cos_scaling_factor):
        super().__init__()
        self.comparison_value = comparison_value
        self.cos_scaling_factor = cos_scaling_factor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (256,)
        _gt_cos_kernel[grid](
            x, out, n,
            self.comparison_value, self.cos_scaling_factor,
            BLOCK=1024,
        )
        return out
