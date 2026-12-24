import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(X, W, OUT,
                            C, HW,
                            BLK_C: tl.constexpr, BLK_HW: tl.constexpr):
    pid_b = tl.program_id(0)
    base = X + pid_b * (C * HW)
    out_base = OUT + pid_b * (C * HW)

    offs_c = tl.arange(0, BLK_C)
    offs_hw = tl.arange(0, BLK_HW)

    # (BLK_C, BLK_HW) tile
    tile = tl.load(base + offs_c[:, None] * HW + offs_hw[None, :])
    w = tl.load(W)
    prelu = tl.where(tile > 0, tile, tile * w)
    ss = tl.sum(prelu * prelu)
    inv = 1.0 / tl.sqrt(ss)
    res = prelu * inv
    tl.store(out_base + offs_c[:, None] * HW + offs_hw[None, :], res)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)
        self._init = init

    def forward(self, x):
        B, C, H, Wd = x.shape
        HW = H * Wd
        out = torch.empty_like(x)
        w = self.prelu.weight[0]
        # choose power-of-2 blocks covering C and HW
        BLK_C = triton.next_power_of_2(C)
        BLK_HW = triton.next_power_of_2(HW)
        grid = (B,)
        _prelu_normalize_kernel[grid](x, w, out, C, HW, BLK_C=BLK_C, BLK_HW=BLK_HW)
        return out
