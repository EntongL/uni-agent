import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice as _tld


# ---------------------------------------------------------------------------
# Persistent strided elementwise kernel implementing:
#   out[b,c,h,w] = acos( clamp( x[b,c,h,w] - sub_value[c,0,0], acos_min, acos_max ) )
#
# x            : (B, C, H, W) contiguous float32
# sub_value    : (C, 1, 1) contiguous float32  -> flattened element c is at offset c
# out          : (B, C, H, W) contiguous float32, same layout as x
#
# Flat linear index i into the contiguous (B,C,H,W) tensor decomposes as
#   b  = i // (C*H*W)
#   c  = (i // (H*W)) % C
#   hw = i %  (H*W)
# so the channel-selecting sub_value offset is exactly c = (i // HW) % C.
# ---------------------------------------------------------------------------
@triton.jit
def _sub_clamp_acos_tile(
    x_ptr,
    sv_ptr,
    out_ptr,
    tile_base,          # int64 flat offset of this tile's first element
    HW_i,               # int, H*W
    C_i,                # int, number of channels
    N,                  # int64, total element count
    ACOS_MIN,           # fp32 scalar
    ACOS_MAX,           # fp32 scalar
    BLOCK_SIZE: tl.constexpr,
):
    offs = tile_base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # channel index per flat offset (integer vector ops)
    c = (offs // HW_i) % C_i
    xv = tl.load(x_ptr + offs, mask=mask)
    # gather sub_value[c]; sv flat layout (C,1,1) => element c at offset c
    svv = tl.load(sv_ptr + c, mask=mask)
    subbed = xv - svv
    clamped = tl.clamp(subbed, ACOS_MIN, ACOS_MAX)
    res = _tld.acos(clamped)
    tl.store(out_ptr + offs, res, mask=mask)


@triton.jit
def _sub_clamp_acos_kernel(
    x_ptr,
    sv_ptr,
    out_ptr,
    N,                  # int64 total elements
    HW_i,               # int H*W
    C_i,                # int C
    ACOS_MIN,
    ACOS_MAX,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    num_tiles = tl.cdiv(N, BLOCK_SIZE)
    # persistent strided loop: program pid owns tiles pid, pid+npg, pid+2*npg, ...
    t = pid
    while t < num_tiles:
        tile_base = t * BLOCK_SIZE
        _sub_clamp_acos_tile(
            x_ptr, sv_ptr, out_ptr,
            tile_base, HW_i, C_i, N,
            ACOS_MIN, ACOS_MAX, BLOCK_SIZE,
        )
        t += npg


def _pick_persistent_grid(num_tiles: int) -> int:
    # Fixed persistent program count, capped so grid stays a sane 1-D size and
    # never exceeds hardware program limits.  num_tiles itself is bounded by
    # ceil(N / BLOCK_SIZE) which for this workload is far below 65535.
    if num_tiles <= 0:
        return 1
    if num_tiles <= 256:
        return int(num_tiles)
    return 256


class ModelNew(nn.Module):
    def __init__(self, sub_value_shape, acos_min, acos_max):
        super().__init__()
        self.sub_value = nn.Parameter(torch.randn(sub_value_shape))
        self.acos_min = acos_min
        self.acos_max = acos_max

    def forward(self, x):
        x = x.contiguous()
        sv = self.sub_value.contiguous()

        shape = x.shape
        # x is (B, C, H, W); sub_value is (C, 1, 1) so its broadcast dim aligns
        # with x dim 1 (the channel axis).
        nd = x.dim()
        C = shape[1]
        HW = 1
        for d in shape[2:]:
            HW = HW * d
        N = x.numel()

        out = torch.empty_like(x)

        BLOCK_SIZE = 1024
        num_tiles = (int(N) + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid0 = _pick_persistent_grid(num_tiles)

        _sub_clamp_acos_kernel[(grid0,)](
            x, sv, out,
            N, HW, C,
            self.acos_min, self.acos_max,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
