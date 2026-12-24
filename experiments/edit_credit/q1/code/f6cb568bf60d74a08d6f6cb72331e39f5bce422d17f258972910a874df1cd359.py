import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(X, Y, N, H, W, s0, s1):
    pid = tl.program_id(0)
    i0 = pid // (H * W)
    rem = pid % (H * W)
    i1 = rem // W
    i2 = rem % W

    s0i = s0.to(tl.int32)
    s1i = s1.to(tl.int32)

    # out[i0,i1,i2] = in[(i0 - s0) % N, (i1 - s1) % H, i2]
    src0 = (i0 - s0i) % N
    src1 = (i1 - s1i) % H

    src_idx = src0 * (H * W) + src1 * W + i2
    dst_idx = i0 * (H * W) + i1 * W + i2

    val = tl.load(X + src_idx)
    tl.store(Y + dst_idx, val)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        N, H, W = x.shape
        y = torch.empty_like(x)
        s0 = self.shift[0]
        s1 = self.shift[1]
        _roll3d_kernel[(N * H * W,)](x, y, N, H, W, s0, s1)
        return y
