import torch
import torch.nn as nn
import triton
import triton.language as tl


# Each program reduces one output pixel (N, C, OH_out, OW_out) of adaptive_avg_pool2d
# over its adaptive input region, applying ReLU to each element before averaging.
#
# adaptive_avg_pool2d output pixel `o` (0-indexed) over input size I, output size O maps to
#   in_start = floor(o * I / O)
#   in_end   = floor((o + 1) * I / O)
# We tile the reduction region into BLOCK_IN tiles along one input axis to bound register use,
# looping over the full inner region in 2D tiles.
@triton.jit
def _relu_adaptive_avg_pool2d_kernel(
    X,                       # *fp input, shape (N, C, IH, IW) contiguous
    OUT,                     # *fp output, shape (N, C, OH, OW) contiguous
    N, C, IH, IW, OH, OW,
    TILE_IH, TILE_IW,        # inner tile dims (must be power-of-2-ish multiples)
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)

    # adaptive input region for this output pixel
    hs = (pid_oh * IH) // OH          # h start (inclusive)
    he = ((pid_oh + 1) * IH) // OH    # h end (exclusive)
    ws = (pid_ow * IW) // OW
    we = ((pid_ow + 1) * IW) // OW

    plane_base = X + ((pid_n * C + pid_c) * IH) * IW

    hcnt = he - hs
    wcnt = we - ws

    acc = tl.zeros((TILE_IH, TILE_IW), dtype=X.dtype.element_ty)

    # Loop over full-row tiles within the region height, full-width tiles within width.
    for hb in tl.range(0, hcnt, TILE_IH):
        hr = hs + hb + tl.arange(0, TILE_IH)          # absolute h rows
        h_ok = (hb + tl.arange(0, TILE_IH)) < hcnt
        for wb in tl.range(0, wcnt, TILE_IW):
            wr = ws + wb + tl.arange(0, TILE_IW)      # absolute w cols
            w_ok = (wb + tl.arange(0, TILE_IW)) < wcnt
            ptrs = plane_base + (hr[:, None] * IW + wr[None, :])
            mask = h_ok[:, None] & w_ok[None, :]
            vals = tl.load(ptrs, mask=mask, other=0.0)
            vals = tl.maximum(vals, 0.0)              # ReLU
            acc += tl.where(mask, vals, 0.0)

    denom = (hcnt * wcnt).to(acc.dtype)
    result = tl.sum(acc) / denom

    out_idx = (((pid_n * C + pid_c) * OH + pid_oh) * OW + pid_ow)
    tl.store(OUT + out_idx, result)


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

        # Choose inner tile dims that keep acc small while tiling the adaptive region.
        # Region here is up to IH/OH x IW/OW per output pixel. Cap tile so product <= ~4096.
        tile_area = 4096
        # Prefer splitting the larger region dim more.
        rh_max = (IH + OH - 1) // OH          # max region height
        rw_max = (IW + OW - 1) // OW          # max region width
        # pick TILE_IH as largest pow2 <= min(rh_max, sqrt(area)) but >=1
        import math
        def _p2_le(v):
            v = max(1, int(v))
            p = 1
            while p * 2 <= v:
                p *= 2
            return p
        TILE_IH = _p2_le(min(rh_max, int(math.sqrt(tile_area)) + 1))
        TILE_IW = _p2_le(min(rw_max, max(1, tile_area // TILE_IH)))
        TILE_IH = max(1, TILE_IH)
        TILE_IW = max(1, TILE_IW)

        grid = (N, C, OH, OW)
        _relu_adaptive_avg_pool2d_kernel[grid](
            x, out, N, C, IH, IW, OH, OW, TILE_IH, TILE_IW,
        )
        return out
