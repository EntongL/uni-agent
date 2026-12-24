import torch
import torch.nn as nn
import triton
import triton.language as tl

from triton.language.extra import libdevice


@triton.jit
def _expabs_f32c2_r_f32c2(
    RE_P, IM_P, OUT_P,
    n, BLK: tl.constexpr,
):
    start = tl.program_id(0) * BLK
    for base in tl.range(start, n, tl.num_programs(0) * BLK):
        offs = base + tl.arange(0, BLK)
        m = offs < n
        re0 = tl.load(RE_P + offs, mask=m)
        im0 = tl.load(IM_P + offs, mask=m)
        r0 = re0 * re0 + im0 * im0
        r1 = libdevice.expf(tl.sqrt(r0))
        tl.store(OUT_P + offs, r1, mask=m)


def _fixed_grid() -> int:
    return 256


def _expabs_f32c2_r_f32c2_launch(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x.real.contiguous())
    if x.numel() == 0:
        return out
    re_v = x.real.contiguous()
    im_v = x.imag.contiguous()
    numel = x.numel()
    _expabs_f32c2_r_f32c2[(_fixed_grid(),)](
        re_v, im_v, out, numel, BLK=1024)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _expabs_f32c2_r_f32c2_launch(x)
