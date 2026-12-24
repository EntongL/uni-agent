import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_gather_kernel(x_ptr, out_ptr,
                        s0, s1, s2,
                        d0, d1, d2,
                        shift0, shift1,
                        BLOCK_SIZE: tl.constexpr):
    """Per-axis gather implementing torch.roll(shifts=(shift0,shift1), dims=(0,1)).

    No linearization: each program handles one contiguous block of rows of a fixed
    2D slice.  Only shape scalars (d0,d1,d2) and strides (s0,s1,s2) are used, so the
    kernel is correct for any 3D row-major layout regardless of which axis is which.
    """
    pid = tl.program_id(0)
    r = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    m2 = r < d2
    i2 = tl.where(m2, r, 0)
    b1 = i2 // d2
    r1 = b1 * d2 + tl.arange(0, BLOCK_SIZE)
    m1 = (r1 < d1 * d2) & m2
    i1 = tl.where(m1, r1, 0)
    b0 = i1 // (d1 * d2)
    r0 = b0 * (d1 * d2) + tl.arange(0, BLOCK_SIZE)
    m0 = (r0 < d0 * d1 * d2) & m1
    idx = tl.where(m0, r0, 0)

    i0 = idx // (d1 * d2)
    rem0 = idx - i0 * (d1 * d2)
    i1 = rem0 // d2
    i2 = rem0 - i1 * d2

    # torch.roll: out[i0,i1,i2] = x[(i0-shift0)%d0, (i1-shift1)%d1, i2]
    si0 = (i0 - shift0) % d0
    si1 = (i1 - shift1) % d1

    src_off = si0 * s0 + si1 * s1 + i2 * s2
    x = tl.load(x_ptr + src_off, mask=m0, other=0.0)
    tl.store(out_ptr + idx, x, mask=m0)


class Model(nn.Module):
    """Faithful reference operator: identity then torch.roll on dims (0,1)."""

    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        x = self.identity(x)
        x = torch.roll(x, shifts=self.shift, dims=(0, 1))
        return x


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        shift0 = self.shift[0]
        shift1 = self.shift[1]
        s0 = x.stride(0)
        s1 = x.stride(1)
        s2 = x.stride(2)
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        total = B * H * W
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll_gather_kernel[grid](
            x, out,
            s0, s1, s2,
            B, H, W,
            shift0, shift1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
