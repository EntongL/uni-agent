import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(X, Y, N, H, W, s0, s1, total):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    hw = H * W
    for idx in range(pid, total, nprog):
        i0 = idx // hw
        rem = idx % hw
        i1 = rem // W
        i2 = rem % W

        # out[i0,i1,i2] = in[(i0 - s0) % N, (i1 - s1) % H, i2]
        src0 = (i0 - s0) % N
        src1 = (i1 - s1) % H

        src_idx = src0 * hw + src1 * W + i2
        dst_idx = idx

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
        total = N * H * W
        s0 = self.shift[0]
        s1 = self.shift[1]
        _roll3d_kernel[(256,)](x, y, N, H, W, s0, s1, total)
        return y
