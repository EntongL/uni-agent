import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_clone_kernel(x_ptr, out_ptr, n_elements, min_value, max_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.minimum(tl.maximum(x, min_value), max_value)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, max_value, min_value):
        super().__init__()
        self.max_value = max_value
        self.min_value = min_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _clip_clone_kernel[grid](
            x, out, n_elements, self.min_value, self.max_value, BLOCK=BLOCK
        )
        return out
