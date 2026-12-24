import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, y_ptr,
                 N0, N1, N2,
                 s0eff, s1eff, s2eff,
                 BLOCK: tl.constexpr):
    # Exact torch.roll(x, (s0,s1), dims=(0,1)) via contiguous flat mapping.
    # out[i0,i1,i2] = x[(i0-s0)%N0, (i1-s1)%N1, i2]
    #   = x_flat[ ((i0-s0)%N0)*(N1*N2) + ((i1-s1)%N1)*N2 + i2 ]
    # All flat math is 32-bit safe (numel ~ 5e5); use tl.div/tl.mod (32-bit
    # floor ops) and a single contiguous load so the i1,i2 plane shift stays
    # fully coalesced.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N0 * N1 * N2
    m = offs < total

    i0 = tl.div(offs, N1 * N2)
    r = tl.mod(offs, N1 * N2)
    i1 = tl.div(r, N2)
    i2 = tl.mod(r, N2)

    si0 = (i0 - s0eff) % N0
    si1 = (i1 - s1eff) % N1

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
        _roll_kernel[grid](x, out, n0, n1, n2, s0eff, s1eff, 0, BLOCK=BLOCK)
        return out
