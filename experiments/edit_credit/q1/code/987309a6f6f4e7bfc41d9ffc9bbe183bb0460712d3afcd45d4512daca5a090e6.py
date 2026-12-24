import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_hardswish_kernel(x_ptr, multiplier_ptr, out_ptr, n_elements,
                          BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    m = tl.load(multiplier_ptr)
    y = x * m
    # Hardswish: x * relu6(x + 3) / 6
    result = y * tl.maximum(tl.minimum(y + 3, 6), 0) / 6
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier_value):
        super().__init__()
        self.multiplier = nn.Parameter(torch.tensor(multiplier_value))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 4096
        grid = (triton.cdiv(n_elements, BLOCK),)
        _mul_hardswish_kernel[grid](x, self.multiplier, out, n_elements,
                                    BLOCK=BLOCK)
        return out
