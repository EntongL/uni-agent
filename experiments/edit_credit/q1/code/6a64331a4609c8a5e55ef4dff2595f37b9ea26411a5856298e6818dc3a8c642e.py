import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_mul_kernel(x_ptr, out_ptr, clamp_value, factor, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        x = tl.minimum(tl.maximum(x, 0.0), clamp_value)
        y = x * factor
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_value, factor):
        super().__init__()
        self.clamp_value = clamp_value
        self.factor = factor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _clamp_mul_kernel[grid](
            x,
            out,
            self.clamp_value,
            self.factor,
            n_elements,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
