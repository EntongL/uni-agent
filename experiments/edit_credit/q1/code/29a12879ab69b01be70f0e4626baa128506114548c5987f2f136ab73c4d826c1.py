import torch
import torch.nn as nn
import triton
import triton.language as tl

_cann_ld = tl.extra.cann.libdevice
_libdev_acos = _cann_ld.acos


@triton.jit
def _sub_clamp_acos_kernel(
    X_ptr, SUB_ptr, OUT_ptr,
    C, HW,
    COS_MIN, COS_MAX,
    TILE: tl.constexpr,
):
    plane = tl.program_id(0)
    tile = tl.program_id(1)
    c = plane % C
    sub = tl.load(SUB_ptr + c)

    lane = tl.arange(0, TILE)
    inner_base = tile.to(tl.int64) * TILE
    plane_base = plane.to(tl.int64) * HW
    offs = plane_base + inner_base + lane

    remain = HW - inner_base
    valid = lane < remain

    x = tl.load(X_ptr + offs, mask=valid)
    y = x - sub
    y = tl.maximum(y, COS_MIN)
    y = tl.minimum(y, COS_MAX)
    y = _libdev_acos(y)
    tl.store(OUT_ptr + offs, y, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, sub_value_shape, acos_min, acos_max):
        super().__init__()
        self.sub_value = nn.Parameter(torch.randn(sub_value_shape))
        self.acos_min = acos_min
        self.acos_max = acos_max
        self._C_init = int(sub_value_shape[0])

    def forward(self, x):
        x = x.contiguous()
        shp = x.shape
        N = int(shp[0])
        C = self._C_init
        total = int(x.numel())
        num_planes = N * C
        HW = total // num_planes

        sub_flat = self.sub_value.reshape(-1)
        out = torch.empty_like(x)

        TILE = 1024
        tiles_per_plane = triton.cdiv(HW, TILE)
        grid = (num_planes, tiles_per_plane)
        _sub_clamp_acos_kernel[grid](
            x, sub_flat, out,
            C, HW,
            float(self.acos_min), float(self.acos_max),
            TILE=TILE,
        )
        return out
