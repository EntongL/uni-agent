import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_cos_kernel(X, Out, comparison_value, cos_scaling_factor, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    result = tl.cos((x > comparison_value).to(tl.float32) * cos_scaling_factor)
    tl.store(Out + offs, result, mask=mask)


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
            x, out,
            self.comparison_value, self.cos_scaling_factor,
            n, BLOCK=1024,
            num_warps=4,
        )
        return out
