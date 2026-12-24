import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_lt_kernel(x_ptr, out_ptr, multiplier, threshold, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.lt(x * multiplier, threshold)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x, threshold):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _mul_lt_kernel[grid](
            x, out, self.multiplier, threshold, n_elements, BLOCK=BLOCK
        )
        return out
