import torch
import torch.nn as nn
import triton
import triton.language as tl


# BiSheng/Ascend UB (on-chip uniform buffer) budget is 1572864 fp32 bits per block,
# and a single 512-wide vector (5120-bit array + its reduction accumulator) overflows
# even at 256-wide halves.  So each row is processed by one program in small 64-wide
# chunks.  The only per-row carry is the scalar sum-of-squares (a scalar, never a
# chunk-sized vector); the per-chunk live footprint stays far below the UB ceiling.
# No cross-program reduction and no min()-wrapped grid: grid = N (<= 65535).
@triton.jit
def _prelu_normalize_kernel(X, Y, alpha, R: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    base = row * R
    a = tl.load(alpha)
    offs = tl.arange(0, B)              # B = 64 chunk width

    # pass 1: PReLU + accumulate scalar sum-of-squares over dim=1
    ss = 0.0
    for i in range(0, R, B):
        x = tl.load(X + base + i + offs)
        p = tl.maximum(x, 0.0) + a * tl.minimum(x, 0.0)
        ss += tl.sum(p * p)
    norm = tl.sqrt(ss)

    # pass 2: reload, PReLU, normalize by the per-row norm, store
    for i in range(0, R, B):
        x = tl.load(X + base + i + offs)
        p = tl.maximum(x, 0.0) + a * tl.minimum(x, 0.0)
        tl.store(Y + base + i + offs, p / norm)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        alpha = self.prelu.weight
        N, C, H, W = x.shape
        r = C * H * W
        out = torch.empty_like(x)
        _prelu_normalize_kernel[(N,)](x, out, alpha, R=r, B=64)
        return out
