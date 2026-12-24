import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_mul_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    clamp_value,
    factor,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.minimum(tl.maximum(x, 0.0), clamp_value)
        y = y * factor
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_value, factor):
        super().__init__()
        self.clamp_value = clamp_value
        self.factor = factor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (256,)
        BLOCK = 1024
        _clamp_mul_kernel[grid](
            x,
            out,
            n,
            self.clamp_value,
            self.factor,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
