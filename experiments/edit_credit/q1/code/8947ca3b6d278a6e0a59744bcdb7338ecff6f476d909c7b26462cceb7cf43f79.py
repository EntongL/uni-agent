import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, size0, size1, size2, shift0, shift1,
                 BLOCK: tl.constexpr):
    # Each program handles one (i0, i1) row of size2 elements.
    p = tl.program_id(0)
    i0 = p // size1
    i1 = p % size1
    # source coords with wraparound
    src0 = (i0 - shift0) % size0
    src1 = (i1 - shift1) % size1
    src_row = x_ptr + (src0 * size1 + src1) * size2
    offs = tl.arange(0, BLOCK)
    mask = offs < size2
    vals = tl.load(src_row + offs, mask=mask)
    dst_row = out_ptr + (i0 * size1 + i1) * size2
    tl.store(dst_row + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        out = torch.empty_like(x)
        size0, size1, size2 = x.shape
        shift0 = self.shift[0] % size0
        shift1 = self.shift[1] % size1
        grid = (size0 * size1,)
        _roll_kernel[grid](
            x, out, size0, size1, size2, shift0, shift1,
            BLOCK=triton.next_power_of_2(size2),
        )
        return out
