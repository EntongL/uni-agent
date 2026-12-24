import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(Xp, Wp, Pp, C, HW, HW_PER_PROG,
                  TILE_HW: tl.constexpr):
    # grid (B, C, SPLIT): SPLIT = max(1, HW // HW_PER_PROG).
    # P[b,c,hw] = PReLU(x[b,c,hw]) with per-channel weight W[c] (NCHW layout).
    b = tl.program_id(0)
    c = tl.program_id(1)
    split = tl.program_id(2)
    wc = tl.load(Wp + c)
    base = b * C * HW + c * HW + split * HW_PER_PROG
    hvec = tl.arange(0, TILE_HW)
    for h in range(HW_PER_PROG // TILE_HW):
        hw = h * TILE_HW + hvec
        off = base + hw
        x = tl.load(Xp + off)
        y = x * wc + tl.minimum(x, 0.0) * (1.0 - wc)
        tl.store(Pp + off, y)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.weight = nn.Parameter(torch.full((num_parameters,), init, dtype=torch.float32))

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        HW_PER_PROG = HW
        SPLIT = max(1, HW // HW_PER_PROG)
        TWH = triton.next_power_of_2(HW_PER_PROG)
        P = torch.empty_like(x)
        _prelu_kernel[(B, C, SPLIT)](x, self.weight, P, C, HW, HW_PER_PROG,
                                     TILE_HW=TWH)
        return [P]
