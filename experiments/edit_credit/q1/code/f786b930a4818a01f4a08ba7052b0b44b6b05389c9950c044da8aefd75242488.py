import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sub_two_kernel(x_ptr, out_ptr, n_elements, sub_val1, sub_val2, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = x - sub_val1 - sub_val2
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, sub_val1, sub_val2):
        super().__init__()
        self.sub_val1 = sub_val1
        self.sub_val2 = sub_val2

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _sub_two_kernel[grid](
            x, out, n_elements, self.sub_val1, self.sub_val2, BLOCK=BLOCK
        )
        return out
