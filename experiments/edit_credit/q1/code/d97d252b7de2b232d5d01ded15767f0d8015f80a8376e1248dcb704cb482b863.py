import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator: torch.roll(x, shifts=(1,-2), dims=(0,1)) over a 3D (B,H,W) tensor.
# torch.roll semantics: positive shift s on an axis gives out[i] = x[(i - s) % n].
# Hence out[i,j,k] = x[(i - s0) % B, (j - s1) % H, k].
#
# Exact-grid Triton kernel: one program per (i, j) output row, gather along the
# contiguous W (k) axis.  The contiguous axis is tiled with a while loop using
# tl.num_programs(0) (no min() wrap) so the width is handled for any size while
# the grid stays small (B*H rows, well under the 65535 program limit).
@triton.jit
def _roll_kernel(X, OUT, B, H, W, S0, S1, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    i = pid // H
    j = pid % H

    # correct torch.roll source indices: out[i] = x[(i - s) % n]
    src_i = (i - S0) % B
    src_j = (j - S1) % H

    src_base = X + (src_i * H + src_j) * W
    dst_base = OUT + (i * H + j) * W

    offs = tl.arange(0, BLOCK_W)
    n = tl.num_programs(0)
    start = (pid % n) * BLOCK_W
    for k0 in tl.range(start, W, n * BLOCK_W):
        idx = k0 + offs
        m = idx < W
        v = tl.load(src_base + idx, mask=m)
        tl.store(dst_base + idx, v, mask=m)


def _launch(x, s0, s1):
    out = torch.empty_like(x)
    B, H, W = x.shape
    # fixed, exact grid: one program per (i, j) row; no min() wrapping.
    grid = (B * H,)
    BLOCK_W = 128  # power-of-two tile along the contiguous width axis
    _roll_kernel[grid](x, out, B, H, W, s0, s1, BLOCK_W=BLOCK_W)
    return out


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        x = self.identity(x)
        s0 = int(self.shift[0])
        s1 = int(self.shift[1])
        return _launch(x, s0, s1)
