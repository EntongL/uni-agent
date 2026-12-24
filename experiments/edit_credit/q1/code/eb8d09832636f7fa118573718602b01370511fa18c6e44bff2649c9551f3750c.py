import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra.cann import libdevice as tld


@triton.jit
def _acos_triu_kernel(X, OUT,
                      B, R, C,
                      BR: tl.constexpr, BC: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_r = tl.program_id(1)
    pid_c = tl.program_id(2)

    offs_r = pid_r * BR + tl.arange(0, BR)
    offs_c = pid_c * BC + tl.arange(0, BC)

    mask_r = offs_r < R
    mask_c = offs_c < C
    mask = mask_r[:, None] & mask_c[None, :]

    base = pid_b * R * C
    xp = X + base + offs_r[:, None] * C + offs_c[None, :]
    xv = tl.load(xp, mask=mask)

    av = tld.acos(xv)

    # triu on the last two dims: keep where col >= row
    upper = (offs_c[None, :] >= offs_r[:, None])
    res = tl.where(upper & mask, av, 0.0)
    tl.store(OUT + base + offs_r[:, None] * C + offs_c[None, :], res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        R = x.shape[-2]
        C = x.shape[-1]
        B = x.numel() // (R * C)
        xf = x.reshape(B, R, C)
        out = torch.empty_like(x)
        of = out.reshape(B, R, C)
        BR = min(triton.next_power_of_2(R), 64)
        BC = min(triton.next_power_of_2(C), 64)
        grid = (B, triton.cdiv(R, BR), triton.cdiv(C, BC))
        _acos_triu_kernel[grid](xf, of, B, R, C, BR=BR, BC=BC)
        return out
