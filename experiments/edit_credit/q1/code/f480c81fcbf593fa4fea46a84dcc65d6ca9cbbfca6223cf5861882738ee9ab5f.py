import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


# Each program reduces one output pixel (nc=n*C+c, OH_out, OW_out) of adaptive_avg_pool2d
# over its adaptive input region, applying ReLU to each element before averaging.
#
# adaptive_avg_pool2d output pixel `o` (0-indexed) over input size I, output size O maps to
#   in_start = floor(o * I / O)
#   in_end   = floor((o + 1) * I / O)
# Grid is 3-D (NPU triton caps program_id axes at 3): (N*C, OH, OW).
# The 2-D adaptive input region is tiled by constexpr (TILE_IH, TILE_IW) and reduced to scalar.
@triton.jit
def _relu_adaptive_avg_pool2d_kernel(
    X,                       # *fp input, shape (N, C, IH, IW) contiguous
    OUT,                     # *fp output, shape (N, C, OH, OW) contiguous
    C, IH, IW, OH, OW,
    TILE_IH: tl.constexpr,   # constexpr inner tile height
    TILE_IW: tl.constexpr,   # constexpr inner tile width
):
    pid_nc = tl.program_id(0)         # flattened n*C + c
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)

    # adaptive input region for this output pixel
    hs = (pid_oh * IH) // OH          # h start (inclusive)
    he = ((pid_oh + 1) * IH) // OH    # h end (exclusive)
    ws = (pid_ow * IW) // OW
    we = ((pid_ow + 1) * IW) // OW

    plane_base = X + (pid_nc.to(tl.int64) * IH) * IW

    hcnt = he - hs
    wcnt = we - ws

    offs_ih = tl.arange(0, TILE_IH)
    offs_iw = tl.arange(0, TILE_IW)
    acc = tl.zeros((TILE_IH, TILE_IW), dtype=X.dtype.element_ty)

    for hb in tl.range(0, hcnt, TILE_IH):
        hr_off = hb + offs_ih
        h_ok = hr_off < hcnt
        hr_abs = hs + hr_off
        for wb in tl.range(0, wcnt, TILE_IW):
            wr_off = wb + offs_iw
            w_ok = wr_off < wcnt
            wr_abs = ws + wr_off
            ptrs = plane_base + (hr_abs[:, None].to(tl.int64) * IW + wr_abs[None, :])
            mask = h_ok[:, None] & w_ok[None, :]
            vals = tl.load(ptrs, mask=mask, other=0.0)
            vals = tl.maximum(vals, 0.0)              # ReLU
            acc += tl.where(mask, vals, 0.0)

    denom = (hcnt * wcnt).to(acc.dtype)
    result = tl.sum(acc) / denom

    # OUT layout (N, C, OH, OW): index = (nc*OH + oh)*OW + ow
    out_idx = (pid_nc * OH + pid_oh) * OW + pid_ow
    tl.store(OUT + out_idx, result)


def _p2_le(v):
    v = max(1, int(v))
    p = 1
    while p * 2 <= v:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self._ks_h = int(kernel_size[0])
        self._ks_w = int(kernel_size[1])

    def forward(self, x):
        x = x.contiguous()
        N, C, IH, IW = x.shape
        OH = self._ks_h
        OW = self._ks_w

        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        # Adaptive region per output pixel is at most ceil(IH/OH) x ceil(IW/OW).
        rh_max = (IH + OH - 1) // OH
        rw_max = (IW + OW - 1) // OW
        tile_area = 4096
        TILE_IH = _p2_le(min(rh_max, int(math.sqrt(tile_area)) + 1))
        TILE_IW = _p2_le(min(rw_max, max(1, tile_area // TILE_IH)))
        TILE_IH = max(1, TILE_IH)
        TILE_IW = max(1, TILE_IW)

        grid = (N * C, OH, OW)
        _relu_adaptive_avg_pool2d_kernel[grid](
            x, out, C, IH, IW, OH, OW, TILE_IH, TILE_IW,
        )
        return out
