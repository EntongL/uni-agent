import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _norm_rows_kernel(X, OUT, C, HW, C_TILE: tl.constexpr):
    pid = tl.program_id(0)
    offs_c = tl.arange(0, C_TILE)
    mask = offs_c < C
    base = pid + offs_c * HW
    x = tl.load(X + base, mask=mask, other=0.0)
    sq = tl.sum(tl.where(mask, x * x, 0.0), axis=0)
    inv = 1.0 / tl.sqrt(sq + 1e-12)
    tl.store(OUT + base, x * inv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        y = self.prelu(x)
        N, C, H, Wd = y.shape
        HW = H * Wd
        out = torch.empty_like(y)
        _norm_rows_kernel[(N * HW,)](y, out, C, HW, C_TILE=triton.next_power_of_2(C))
        return out
