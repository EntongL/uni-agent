import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator: torch.roll(x, shifts=(1,-2), dims=(0,1)) over a 3D (B,H,W) tensor.
# torch.roll semantics: positive shift s on an axis gives out[i] = x[(i - s) % n].
# Hence out[i,j,k] = x[(i - s0) % B, (j - s1) % H, k].
#   e.g. shifts=(1,-2): out[i,j,k] = x[(i-1)%B, (j+2)%H, k].
#
# Exact-grid Triton kernel: one program per (i, j) output row, a single vector
# gather along the contiguous W (k) axis.  W_C is a constexpr power of two equal
# to the contiguous width, so tl.arange(0, W_C) is exactly valid and every lane
# is in-bounds -- no mask is used (a masked load/store mis-executes on this NPU
# backend, zeroing a whole row).  Grid is exactly B*H (no min() wrap) and far
# below the 65535 program limit.  Each program performs exactly one load and one
# store; no dynamic trip-count loop is used (those mis-execute on this backend).
@triton.jit
def _roll_kernel(X, OUT, B, H, W, S0, S1, W_C: tl.constexpr):
    pid = tl.program_id(0)
    i = pid // H
    j = pid % H

    # torch.roll source indices: out[i] = x[(i - s) % n]  (note the minus sign).
    src_i = (i - S0) % B
    src_j = (j - S1) % H

    src = X + (src_i * H + src_j) * W
    dst = OUT + (i * H + j) * W

    k = tl.arange(0, W_C)
    v = tl.load(src + k)
    tl.store(dst + k, v)


def _launch(x, s0, s1):
    out = torch.empty_like(x)
    B, H, W = x.shape
    grid = (B * H,)
    W_C = W  # constexpr power of two equal to the contiguous width
    _roll_kernel[grid](x, out, B, H, W, s0, s1, W_C=W_C)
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
