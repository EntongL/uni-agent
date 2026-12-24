import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_kernel(
    X, W, OUT,
    N, C, HW, TOTAL,
    C_TILE: tl.constexpr,
):
    npg = tl.num_programs(0)
    start = tl.program_id(0)

    offs_c = tl.arange(0, C_TILE)
    mask = offs_c < C
    w = tl.load(W + offs_c, mask=mask, other=0.0)

    for pid in tl.range(start, TOTAL, npg):
        n = pid // HW
        hw = pid % HW
        base = n * (C * HW) + hw
        xptr = X + base + offs_c * HW
        x = tl.load(xptr, mask=mask, other=0.0)

        y = tl.where(x > 0, x, x * w)
        sq = tl.sum(tl.where(mask, y * y, 0.0), axis=0)
        inv = 1.0 / tl.sqrt(sq + 1e-12)

        optr = OUT + base + offs_c * HW
        tl.store(optr, y * inv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        self.weight = nn.Parameter(torch.full((num_parameters,), init, dtype=torch.float32))

    def forward(self, x):
        N, C, H, Wd = x.shape
        HW = H * Wd
        TOTAL = N * HW
        x = x.contiguous()
        out = torch.empty_like(x)
        C_TILE = triton.next_power_of_2(C)
        grid = (256,)
        _prelu_norm_kernel[grid](x, self.weight, out, N, C, HW, TOTAL, C_TILE=C_TILE)
        return out
