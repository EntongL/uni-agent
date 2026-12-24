import torch
import torch.nn as nn
import triton
import triton.language as tl

from triton.language.extra import libdevice


@triton.jit
def _cabsf1024x0(RE_P, IM_P, OUT_P,
                 n, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    m = offs < n
    re0 = tl.load(RE_P + offs, mask=m)
    im0 = tl.load(IM_P + offs, mask=m)
    r0 = re0 * re0 + im0 * im0
    r1 = libdevice.sqrtf(r0)
    r2 = tl.exp(r1)
    tl.store(OUT_P + offs, r2, mask=m)


@triton.jit
def _cabsf_scalar_init(RE_P, IM_P, OUT_P,
                       n, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLK)
    m = offs < n
    re0 = tl.load(RE_P + offs, mask=m)
    im0 = tl.load(IM_P + offs, mask=m)
    r0 = re0 * re0 + im0 * im0
    r1 = libdevice.sqrtf(r0)
    r2 = tl.exp(r1)
    tl.store(OUT_P + offs, r2, mask=m)


def _grid_cabs(n: int) -> int:
    if n <= 0:
        return 1
    return 1 + ((n - 1) >> 10)


def _cabs_f32c2_r_f32c2(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x.real.contiguous())
    if x.numel() == 0:
        return out
    re_v = x.real.contiguous()
    im_v = x.imag.contiguous()
    numel = x.numel()
    if numel > 1024:
        _cabsf1024x0[(256,)](re_v, im_v, out, numel, BLK=1024)
    else:
        _cabsf_scalar_init[(_grid_cabs(numel),)](re_v, im_v, out, numel, BLK=1024)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _cabs_f32c2_r_f32c2(x)
