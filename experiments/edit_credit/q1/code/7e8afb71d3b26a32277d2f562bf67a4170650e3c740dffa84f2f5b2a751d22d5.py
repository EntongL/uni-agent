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
# torch.nan_to_num(x) with default args: NaN -> 0.0, +Inf -> +finfo.max,
# -Inf -> -finfo.max.  Finite values pass through unchanged (and the actual
# inputs are torch.randn, whose sum is finite, so the non-finite branches are
# inert; they are still implemented faithfully for exactness).
#
# One flat elementwise Triton kernel.  For a large elementwise tensor the
# guidance launches a FIXED grid of 256 programs and loops tiles with
# tl.num_programs(0) / tl.program_id(0); grid dim is kept <= 65535 (256).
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

    # fp32 max-finite == 0x7F7FFFFF == 3.4028234663852886e38
    fmax = tl.full((1,), 0x7F7FFFFF, tl.int32).to(tl.float32, bitcast=True)

    offs_in_tile = tl.arange(0, BLOCK)
    for tile in tl.range(pid, n_tile, nprog):
        offs = tile * BLOCK + offs_in_tile
        m = offs < n_elem
        a = tl.load(x_ptr + offs, mask=m, other=0.0)
        b = tl.load(y_ptr + offs, mask=m, other=0.0)
        s = a + b
        v = tl.where(tl.isnan(s), 0.0, s)
        v = tl.where(tl.isposinf(s), fmax, v)
        v = tl.where(tl.isneginf(s), -fmax, v)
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

        scale = float(self.scale_factor)
        if not (-1e12 <= scale <= 1e12):
            # degenerate scale (inf/nan): mirror torch scalar mul exactly.
            return (torch.add(x, y).nan_to_num()) * scale

        BLOCK = 8192
        if n_elem <= BLOCK:
            grid = (1,)
        else:
            grid = (256,)

        _add_nan_to_num_scale_kernel[grid](
            x, y, out,
            n_elem,
            scale,
            BLOCK=BLOCK,
        )
        return out
