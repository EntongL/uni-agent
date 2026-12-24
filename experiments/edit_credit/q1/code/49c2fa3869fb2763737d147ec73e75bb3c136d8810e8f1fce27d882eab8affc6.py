import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(
    x_ptr,
    out_ptr,
    B, H, W,
    s0, s1,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles one output row (o0, o1). W is the inner contiguous dim.
    o0 = tl.program_id(0)
    o1 = tl.program_id(1)

    # Source row: x = roll(x, shifts=(s0,s1), dims=(0,1))
    # out[o0, o1, j] = x[(o0 - s0) % B, (o1 - s1) % H, j]
    i0 = (o0 - s0) % B
    i1 = (o1 - s1) % H

    base_x = x_ptr + (i0 * H + i1) * W
    base_o = out_ptr + (o0 * H + o1) * W

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < W
    val = tl.load(base_x + offs, mask=mask)
    tl.store(base_o + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        x = self.identity(x)
        B, H, W = x.shape
        out = torch.empty_like(x)
        s0 = int(self.shift[0])
        s1 = int(self.shift[1])
        BLOCK_SIZE = triton.next_power_of_2(W)
        _roll_kernel[(B, H)](
            x, out,
            B, H, W,
            s0, s1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
