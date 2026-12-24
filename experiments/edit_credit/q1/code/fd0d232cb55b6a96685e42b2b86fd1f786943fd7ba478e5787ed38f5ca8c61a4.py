import torch
import torch.nn as nn
import triton
import triton.language as tl

from triton.language.extra import libdevice

_L2E = 2.88539008177792708942821500979229648584499616632727273792719039965625


@triton.jit
def _kexpabs_f32c2_r_f32c2_f1024x0(RE_P, IM_P, OUT_P,
                                   n, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    m = offs < n
    re0 = tl.load(RE_P + offs, mask=m)
    im0 = tl.load(IM_P + offs, mask=m)
    r0 = re0 * re0 + im0 * im0
    r1 = libdevice.expf(libdevice.sqrtf(r0))
    tl.store(OUT_P + offs, r1, mask=m)


@triton.jit
def _kexpabs_f32c2_r_f32c2_scalar_init(RE_P, IM_P, OUT_P,
                                       n, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLK)
    m = offs < n
    re0 = tl.load(RE_P + offs, mask=m)
    im0 = tl.load(IM_P + offs, mask=m)
    r0 = re0 * re0 + im0 * im0
    r1 = libdevice.expf(libdevice.sqrtf(r0))
    tl.store(OUT_P + offs, r1, mask=m)


def _grid_expabs(n: int) -> int:
    if n <= 0:
        return 1
    return 1 + ((n - 1) >> 10)


def _expabs_f32c2_r_f32c2(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x.real.contiguous())
    if x.numel() == 0:
        return out
    re_v = x.real.contiguous()
    im_v = x.imag.contiguous()
    numel = x.numel()
    if numel > 1024:
        _kexpabs_f32c2_r_f32c2_f1024x0[(256,)](re_v, im_v, out, numel, BLK=1024)
    else:
        _kexpabs_f32c2_r_f32c2_scalar_init[(_grid_expabs(numel),)](re_v, im_v, out, numel, BLK=1024)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _expabs_f32c2_r_f32c2(x)
