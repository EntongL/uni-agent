import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_shift_kernel(X, Out, min_value, max_value, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    total = N
    for off in range(pid * BLOCK, total, num * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        x = tl.load(X + idx, mask=mask)
        y = tl.minimum(tl.maximum(x, min_value), max_value) - min_value
        tl.store(Out + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, min_value, max_value):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (256,)
        _clamp_shift_kernel[grid](
            x, out, self.min_value, self.max_value, n, BLOCK=4096,
        )
        return out
