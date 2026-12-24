import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra.cann import libdevice as tld


@triton.jit
def _acos_triu_kernel(X, OUT,
                      R, C,
                      BR: tl.constexpr, BC: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_r = pid_r * BR + tl.arange(0, BR)
    offs_c = pid_c * BC + tl.arange(0, BC)

    mask_r = offs_r < R
    mask_c = offs_c < C
    mask = mask_r[:, None] & mask_c[None, :]

    xp = X + offs_r[:, None] * C + offs_c[None, :]
    xv = tl.load(xp, mask=mask)

    av = tld.acos(xv)

    # triu on the 2D matrix: keep where col >= row
    upper = (offs_c[None, :] >= offs_r[:, None])
    res = tl.where(upper & mask, av, 0.0)
    tl.store(OUT + offs_r[:, None] * C + offs_c[None, :], res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x2 = x.reshape(x.shape[-2], x.shape[-1])
        R = x2.shape[0]
        C = x2.shape[1]
        out = torch.empty_like(x)
        o2 = out.reshape(R, C)
        BR = triton.next_power_of_2(R)
        BC = triton.next_power_of_2(C)
        grid = (triton.cdiv(R, BR), triton.cdiv(C, BC))
        _acos_triu_kernel[grid](x2, o2, R, C, BR=BR, BC=BC)
        return out
