import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_add_kernel(
    x_ptr,
    out_ptr,
    numel,
    negative_slope,
    added_value,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, numel, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        x = tl.load(x_ptr + idx, mask=mask)
        y = tl.where(x > 0, x, negative_slope * x)
        y = y + added_value
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, negative_slope, added_value):
        super().__init__()
        self.num_features = num_features
        self.negative_slope = float(negative_slope)
        self.added_value = float(added_value)

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        grid = (256,)
        _leaky_relu_add_kernel[grid](
            x,
            out,
            numel,
            self.negative_slope,
            self.added_value,
            BLOCK=1024,
            num_warps=4,
        )
        return out
