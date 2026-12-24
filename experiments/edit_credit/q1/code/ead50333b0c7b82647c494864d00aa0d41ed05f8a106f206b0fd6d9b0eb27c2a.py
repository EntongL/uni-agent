import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, y_ptr,
                 N0, N1, N2,
                 s0, s1,
                 BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N0 * N1 * N2
    mask = offs < total

    i0 = offs // (N1 * N2)
    i1 = (offs // N2) % N1
    i2 = offs % N2

    src0 = (i0 - s0) % N0
    src1 = (i1 - s1) % N1
    src2 = i2

    src = src0 * (N1 * N2) + src1 * N2 + src2
    x = tl.load(x_ptr + src, mask=mask)
    tl.store(y_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        s0 = int(self.shift[0])
        s1 = int(self.shift[1])
        n0, n1, n2 = x.shape
        out = torch.empty_like(x)
        BLOCK = 128
        total = n0 * n1 * n2
        grid = ((total + BLOCK - 1) // BLOCK,)
        _roll_kernel[grid](x, out, n0, n1, n2, s0, s1, BLOCK=BLOCK)
        return out
