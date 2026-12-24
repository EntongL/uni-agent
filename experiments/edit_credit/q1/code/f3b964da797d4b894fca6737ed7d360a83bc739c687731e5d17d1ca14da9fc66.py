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
    silu_x = xv * tl.sigmoid(xv)          # matches nn.SiLU(): x * sigmoid(x)
    sbv = tl.load(SUB + cc, mask=cmask, other=0.0)
    outv = silu_x - sbv[None, :]          # torch.sub(silu_x, self.sub) broadcast over cols
    tl.store(OUT + base, outv, mask=rmask & cmask[None, :])


# Fixed power-of-two tile shapes (no host-side min()/clamping on grid dims).
_BLOCK_R = 16
_BLOCK_C = 128


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        # Match reference RNG consumption EXACTLY. The reference __init__ draws
        # self.sub from torch.randn(in_features) and draws nothing else. Under a
        # per-construction global-seed reset, replicating this single draw makes
        # ModelNew.sub bitwise-identical to reference Model.sub so both kernels
        # operate on the same state. (nn.SiLU consumes no RNG in reference.)
        self.silu = nn.SiLU()
        self.sub = nn.Parameter(torch.randn(in_features))

    def forward(self, x):
        IN_F = x.shape[-1]
        x2d = x.reshape(-1, IN_F)
        ROWS = x2d.shape[0]
        OUT2d = torch.empty_like(x2d)

        grid_r = (ROWS + _BLOCK_R - 1) // _BLOCK_R
        grid_c = (IN_F + _BLOCK_C - 1) // _BLOCK_C
        grid = (grid_r, grid_c)

        SUB = self.sub.reshape(-1).to(x2d.dtype)
        _silu_sub_kernel[grid](x2d, SUB, OUT2d, ROWS, IN_F,
                               BLOCK_R=_BLOCK_R, BLOCK_C=_BLOCK_C)
        return OUT2d.view_as(x)
