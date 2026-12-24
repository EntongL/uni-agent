import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_shift_kernel(x_ptr, out_ptr, n_elements, min_value, max_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for i in range(pid, n_elements, num_progs * BLOCK):
        offs = i * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        x = tl.minimum(tl.maximum(x, min_value), max_value)
        x = x - min_value
        tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, min_value, max_value):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _clamp_shift_kernel[grid](
            x, out, n_elements, self.min_value, self.max_value,
            BLOCK=BLOCK,
        )
        return out
