import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_add_kernel(X, Out, n_elements, negative_slope, added_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = tl.cdiv(n_elements, BLOCK)
    for tile in range(pid, total, num_progs):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(X + offs, mask=mask)
        y = tl.where(x > 0, x, negative_slope * x)
        y = y + added_value
        tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, negative_slope, added_value):
        super().__init__()
        self.negative_slope = negative_slope
        self.added_value = added_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _leaky_relu_add_kernel[grid](
            x, out, n_elements,
            self.negative_slope, self.added_value,
            BLOCK=BLOCK,
        )
        return out
