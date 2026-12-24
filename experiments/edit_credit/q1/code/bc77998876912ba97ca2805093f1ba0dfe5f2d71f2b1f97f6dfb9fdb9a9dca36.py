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
    # out[o0, o1, j] = x[src0(o0), src1(o1), j]
    # src0 = (o0 - s0) mod B ; src1 = (o1 - s1) mod H
    o0 = tl.program_id(0)
    o1 = tl.program_id(1)

    i0 = (o0 - s0) % B
    i1 = (o1 - s1) % H

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < W
    src = (i0 * H + i1) * W + offs
    dst = (o0 * H + o1) * W + offs
    val = tl.load(x_ptr + src, mask=mask)
    tl.store(out_ptr + dst, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        x = self.identity(x)
        B, H, W = x.shape
        out = torch.empty((B, H, W), dtype=x.dtype, device=x.device)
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
