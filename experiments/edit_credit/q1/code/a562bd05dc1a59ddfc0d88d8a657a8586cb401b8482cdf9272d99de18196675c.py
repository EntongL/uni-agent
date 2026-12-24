import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_add_kernel(X, Out, N, negative_slope, added_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(0, N, num_progs * BLOCK):
        idx = off + pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        y = tl.where(x > 0, x, x * negative_slope)
        y = y + added_value
        tl.store(Out + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, negative_slope, added_value):
        super().__init__()
        self.negative_slope = negative_slope
        self.added_value = added_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (256,)
        _leaky_relu_add_kernel[grid](
            x, out, n, self.negative_slope, self.added_value,
            BLOCK=block, num_warps=4,
        )
        return out
