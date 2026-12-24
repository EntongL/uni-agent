import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_sub_kernel(X, SUB, OUT,
                     ROWS, IN_F,
                     BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    r0 = tl.program_id(0) * BLOCK_R
    c0 = tl.program_id(1) * BLOCK_C

    rr = r0 + tl.arange(0, BLOCK_R)
    cc = c0 + tl.arange(0, BLOCK_C)

    cmask = cc < IN_F
    rmask = rr[:, None] < ROWS
    base = rr[:, None] * IN_F + cc[None, :]

    xv = tl.load(X + base, mask=rmask & cmask[None, :], other=0.0)
    silu_x = xv * tl.sigmoid(xv)
    sbv = tl.load(SUB + cc, mask=cmask, other=0.0)
    outv = silu_x - sbv[None, :]
    tl.store(OUT + base, outv, mask=rmask & cmask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.IN_F = int(in_features)
        self.sub = nn.Parameter(torch.empty(in_features))

    def forward(self, x):
        IN_F = self.IN_F
        flat2d = x.reshape(-1, IN_F)
        ROWS = flat2d.shape[0]
        OUT = torch.empty_like(flat2d)

        BLOCK_C = min(triton.next_power_of_2(IN_F), 128)
        BLOCK_R = 16
        grid = (triton.cdiv(ROWS, BLOCK_R), triton.cdiv(IN_F, BLOCK_C))

        SUB = self.sub.reshape(-1)
        _silu_sub_kernel[grid](flat2d, SUB, OUT, ROWS, IN_F,
                               BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return OUT.view_as(x)
