import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, size0, size1, size2, shift0, shift1,
                 BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one (i, j) row of length size2
    # total rows = size0 * size1
    i = pid // size1
    j = pid % size1
    # source coords after inverse roll
    # out[i, j, k] = x[(i - shift0) % size0, (j - shift1) % size1, k]
    src_i = (i - shift0) % size0
    src_j = (j - shift1) % size1
    base = (src_i * size1 + src_j) * size2
    offs = tl.arange(0, BLOCK)
    mask = offs < size2
    vals = tl.load(x_ptr + base + offs, mask=mask)
    tl.store(out_ptr + (i * size1 + j) * size2 + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        out = torch.empty_like(x)
        size0, size1, size2 = x.shape
        shift0, shift1 = self.shift
        BLOCK = 256
        grid = (size0 * size1,)
        _roll_kernel[grid](x, out, size0, size1, size2, shift0, shift1,
                           BLOCK=BLOCK)
        return out
