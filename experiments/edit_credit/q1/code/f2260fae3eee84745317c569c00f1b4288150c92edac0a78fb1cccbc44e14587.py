import math

import torch
import triton
import triton.language as tl

_PI = math.pi  # Python double constant; identical value to math.pi/torch pi used by reference


@triton.jit
def _row_argmax_sinc_kernel(
    x_ptr, out_ptr,
    C, HW,
    PI: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)

    # pid enumerates a flat row-major (batch, height, width) grid.
    # argmax over dim=1 of [B, C, H, W] == argmax over flat index c*HW + hw
    # (contiguous). One program per row of the 2D view x2 = x.view(B, C*HW).
    base = x_ptr + pid * (C * HW)
    offs = tl.arange(0, BLOCK_SIZE)

    # ---- pass 1: per-row maximum (scalar) ----
    rowmax = tl.full((), float('-inf'), tl.float32)
    for c in tl.range(0, C):
        val = tl.load(base + c * HW + offs)
        rowmax = tl.maximum(rowmax, tl.max(val))

    # ---- pass 2: first (lowest c) flat index where value == rowmax ----
    best_c = C
    best_i = 0
    for c in tl.range(0, C):
        val = tl.load(base + c * HW + offs)
        is_max = (val == rowmax)
        cnt = tl.sum(is_max.to(tl.int32))
        first_i = tl.sum(is_max.to(tl.int32) * offs)
        has = cnt > 0
        best_c = tl.where(has, c, best_c)
        best_i = tl.where(has, first_i, best_i)

    idx = best_c * HW + best_i
    idx_f = idx.to(tl.float32)
    t = PI * idx_f
    y = tl.sin(t) / t
    y = tl.where(idx_f == 0.0, 1.0, y)
    tl.store(out_ptr + pid, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shp = x.shape
        B = shp[0]
        C = shp[1]
        HW = 1
        for d in shp[2:]:
            HW *= d
        out = torch.empty((B, HW), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = triton.next_power_of_2(C * HW)
        _row_argmax_sinc_kernel[(B, HW)](
            x, out,
            C, HW,
            PI=_PI,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
