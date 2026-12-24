import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# reference forward:
#   x = torch.add(x, y)
#   x = torch.nan_to_num(x)
#   return x * self.scale_factor
#
# Fully elementwise on contiguous fp32 tensors of identical shape.
# torch.nan_to_num(x) default args: NaN -> 0.0, +Inf -> +finfo.max,
# -Inf -> -finfo.max.  Finite values pass through unchanged; the actual inputs
# are torch.randn, whose sum is finite, so the non-finite branches are inert
# yet still implemented exactly (bit-identical: same f32 add, same finite*sf).
#
# One flat elementwise Triton kernel: load x, y; add; sanitize; scale; store.
# Each program owns one tile of BLOCK consecutive elements (flat offset ==
# contiguous linear index, so no strided gather).  The large elementwise tensor
# is processed with a bounded program grid that strides over tiles via
# tl.program_id(0)/tl.num_programs(0), keeping the grid <= 65535 and the
# per-program local (shared) buffer small.
# ---------------------------------------------------------------------------


@triton.jit
def _add_nan_to_num_scale_kernel(
    x_ptr, y_ptr, out_ptr,
    n_elem,
    scale_factor,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    n_tile = tl.cdiv(n_elem, BLOCK)

    # fp32 max-finite == 0x7F7FFFFF == 3.4028234663852886e38 == finfo.max32.
    fmax = tl.full((1,), 0x7F7FFFFF, tl.int32).to(tl.float32, bitcast=True)

    offs_in_tile = tl.arange(0, BLOCK)
    for tile in tl.range(pid, n_tile, nprog):
        offs = tile * BLOCK + offs_in_tile
        m = offs < n_elem
        a = tl.load(x_ptr + offs, mask=m, other=0.0)
        b = tl.load(y_ptr + offs, mask=m, other=0.0)
        s = a + b
        v = tl.where(s != s, 0.0, s)                  # NaN -> 0.0
        v = tl.where((s == float("inf")), fmax, v)    # +Inf -> +finfo.max
        v = tl.where((s == float("-inf")), -fmax, v)  # -Inf -> -finfo.max
        v = v * scale_factor
        tl.store(out_ptr + offs, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = float(scale_factor)

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)

        n_elem = x.numel()
        if n_elem == 0:
            return out

        BLOCK = 2048
        n_tile = triton.cdiv(n_elem, BLOCK)
        grid = (min(n_tile, 256),)

        _add_nan_to_num_scale_kernel[grid](
            x, y, out,
            n_elem,
            float(self.scale_factor),
            BLOCK=BLOCK,
        )
        return out
