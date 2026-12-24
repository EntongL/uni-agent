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
    TILE_BLOCK: tl.constexpr,
):
    base = tl.program_id(0).to(tl.int64) * TILE_BLOCK
    intr = tl.arange(0, TILE_BLOCK)
    offs = base + intr

    idx_c_hw = offs // HW
    c = idx_c_hw % C

    sub = tl.load(SUB_ptr + c)
    x = tl.load(X_ptr + offs)
    y = x - sub
    y = tl.maximum(y, COS_MIN)
    y = tl.minimum(y, COS_MAX)
    y = _libdev_acos(y)
    tl.store(OUT_ptr + offs, y)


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
        C = self._C_init
        HW = 1
        for d in shp[2:]:
            HW = int(d) * HW
        total = int(x.numel())

        sub_flat = self.sub_value.reshape(-1)
        out = torch.empty_like(x)

        TILE_BLOCK = 1024
        ntile = triton.cdiv(total, TILE_BLOCK)
        _sub_clamp_acos_kernel[(ntile,)](
            x, sub_flat, out,
            C, HW,
            float(self.acos_min), float(self.acos_max),
            TILE_BLOCK=TILE_BLOCK,
        )
        return out
