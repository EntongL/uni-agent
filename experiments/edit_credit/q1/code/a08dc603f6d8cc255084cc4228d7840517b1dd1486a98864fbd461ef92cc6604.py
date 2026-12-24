import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _equal_multiply_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    # torch.equal(x, y) is a scalar bool: True if all elements equal
    all_equal = tl.min(tl.where(x == y, 1, 0))
    eq_val = tl.where(all_equal == 1, 1, 0)
    result = eq_val * y
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(y)
        N = y.numel()
        BLOCK = 256
        grid = (1,)
        _equal_multiply_kernel[grid](x, y, out, N, BLOCK=BLOCK)
        return out
