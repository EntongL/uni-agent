import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, y_ptr,
                 N0, N1, N2,
                 s0eff, s1eff,
                 BLOCK: tl.constexpr):
    # Exact torch.roll(x, (s0,s1), dims=(0,1)):
    #   out[i0,i1,i2] = x[(i0-s0)%N0, (i1-s1)%N1, i2]
    # Source address is written directly as a NON-NEGATIVE, IN-RANGE, COALESCED
    # expression:
    #   si0 = (i0 + (N0-s0eff)) % N0      # always >= 0, no negative load
    #   si1 = (i1 + (N1-s1eff)) % N1
    #   src = (si0*(N1*N2) + si1*N2 + i2)
    # Every source address lies in [0, N0*N1*N2), so no masked-out load occurs;
    # the i1/i2 plane shift is contiguous along i2 (coalesced).
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N0 * N1 * N2
    m = offs < total

    i0 = offs // (N1 * N2)
    r = offs % (N1 * N2)
    i1 = r // N2
    i2 = r % N2

    si0 = (i0 + (N0 - s0eff)) % N0
    si1 = (i1 + (N1 - s1eff)) % N1

    src = (si0 * (N1 * N2) + si1 * N2 + i2)
    v = tl.load(x_ptr + src, mask=m, other=0.0)
    tl.store(y_ptr + offs, v, mask=m)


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
        s0eff = s0 % n0
        s1eff = s1 % n1
        BLOCK = 128
        total = n0 * n1 * n2
        grid = ((total + BLOCK - 1) // BLOCK,)
        _roll_kernel[grid](x, out, n0, n1, n2, s0eff, s1eff, BLOCK=BLOCK)
        return out
