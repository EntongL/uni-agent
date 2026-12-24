import torch
import torch.nn as nn
import triton
import triton.language as tl


# BiSheng/Ascend UB (on-chip uniform buffer) budget is 1572864 fp32 bits per block.
# A single contiguous 512-wide vector (5120-bit array + its 5120-bit reduction
# accumulator) overflows.  Splitting the 512-wide row into two 256-wide halves keeps
# every live array at 2560 bits (<= budget).  PReLU is linear so the halves are
# independent, and sum(p^2) = sum(p0^2)+sum(p1^2) is a single per-row fp32 reduction
# (no cross-program atomic).
@triton.jit
def _prelu_normalize_kernel(X, Y, alpha, C1: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, C1)              # C1 = 256, two halves of the 512-wide row
    base = row * (2 * C1)
    a = tl.load(alpha)

    x0 = tl.load(X + base + offs)
    x1 = tl.load(X + base + C1 + offs)

    # P(x) = max(x,0) + a*min(x,0)   (a = nn.PReLU scalar weight, fp32)
    p0 = tl.maximum(x0, 0.0) + a * tl.minimum(x0, 0.0)
    p1 = tl.maximum(x1, 0.0) + a * tl.minimum(x1, 0.0)

    # one per-row fp32 reduction; scalars, never carried across a loop
    ss = tl.sum(p0 * p0) + tl.sum(p1 * p1)
    norm = tl.sqrt(ss)

    tl.store(Y + base + offs, p0 / norm)
    tl.store(Y + base + C1 + offs, p1 / norm)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        alpha = self.prelu.weight
        N, C, H, W = x.shape
        r = C * H * W
        out = torch.empty_like(x)
        _prelu_normalize_kernel[(N,)](x, out, alpha, C1=r // 2)
        return out
