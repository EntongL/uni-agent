import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_combine(a, b):
    return a * b


@triton.jit
def _prod_diff_kernel(x1_ptr, x2_ptr, out_ptr,
                      N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base1 = x1_ptr + row * N
    base2 = x2_ptr + row * N
    acc = tl.zeros((BLOCK_SIZE,), dtype=x1_ptr.dtype.element_ty)
    acc += 1.0
    for start in tl.range(0, N, BLOCK_SIZE):
        idx = start + offs
        mask = idx < N
        a = tl.load(base1 + idx, mask=mask)
        b = tl.load(base2 + idx, mask=mask)
        acc *= (a - b)
    out_val = tl.reduce(acc, 0, _mul_combine)
    tl.store(out_ptr + row, out_val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = 128
        grid = (M,)
        _prod_diff_kernel[grid](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
