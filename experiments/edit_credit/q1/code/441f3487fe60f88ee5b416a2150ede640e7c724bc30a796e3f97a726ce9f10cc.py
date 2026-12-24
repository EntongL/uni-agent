import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_add_kernel(X, Out, N, negative_slope, added_value, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, N, num_progs * BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        y = tl.where(x > 0, x, negative_slope * x) + added_value
        tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, negative_slope, added_value):
        super().__init__()
        self.negative_slope = negative_slope
        self.added_value = added_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        _leaky_relu_add_kernel[(256,)](
            x, out, n, self.negative_slope, self.added_value, BLOCK=block
        )
        return out
