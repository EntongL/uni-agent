import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_add_kernel(x_ptr, out_ptr, n, negative_slope, added_value, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    while pid * BLOCK < n:
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.where(x > 0, x, x * negative_slope)
        y = y + added_value
        tl.store(out_ptr + offs, y, mask=mask)
        pid += num_progs


class ModelNew(nn.Module):
    def __init__(self, num_features, negative_slope, added_value):
        super().__init__()
        self.negative_slope = negative_slope
        self.added_value = added_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 256
        _leaky_relu_add_kernel[(256,)](
            x, out, n, self.negative_slope, self.added_value,
            BLOCK=block, num_warps=4,
        )
        return out
