import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice as _tld


# ---------------------------------------------------------------------------
# Operator (reference Model.forward):
#   x      : (B, C, H, W) contiguous float32
#   sub_value : (C, 1, 1) contiguous float32   (broadcasts over B,H,W per channel)
#   out[b,c,h,w] = acos( clamp( x[b,c,h,w] - sub_value[c,0,0], acos_min, acos_max ) )
#
# Decompose the contiguous (B,C,H,W) buffer into (B*C) channel-planes.  Plane
#   p = b*C + c   occupies flat offsets [p*HW, (p+1)*HW)  where HW = H*W.
#   its scalar subtract value is sub_value flat element c = p % C.
#
# Work is flattened into plane-tiles (one contiguous INNER_BLOCK chunk of one
# plane).  A fixed persistent grid strides over plane-tiles.  sub_value is read
# with a SCALAR load (sv_ptr + c, c a 0-d int) -- no vector gather -- which is
# the hazard-free form on this backend.  Tile body inlined in the while loop.
# ---------------------------------------------------------------------------
@triton.jit
def _sub_clamp_acos_kernel(
    x_ptr,
    sv_ptr,
    out_ptr,
    num_planes,            # int, B*C
    HW_i,                  # int, H*W
    C_i,                   # int, C
    tiles_per_plane,       # int, cdiv(HW, INNER_BLOCK)
    ACOS_MIN,
    ACOS_MAX,
    INNER_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total_ptiles = num_planes * tiles_per_plane

    q = pid
    while q < total_ptiles:
        plane = q // tiles_per_plane
        ipt = q % tiles_per_plane
        c = plane % C_i
        # scalar subtract value for this channel plane
        sv_scalar = tl.load(sv_ptr + c)
        plane_base = plane * HW_i + ipt * INNER_BLOCK
        offs = plane_base + tl.arange(0, INNER_BLOCK)
        mask = (offs - plane * HW_i) < HW_i
        xv = tl.load(x_ptr + offs, mask=mask)
        subbed = xv - sv_scalar
        clamped = tl.clamp(subbed, ACOS_MIN, ACOS_MAX)
        res = _tld.acos(clamped)
        tl.store(out_ptr + offs, res, mask=mask)
        q += npg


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
        B = shape[0]
        C = shape[1]
        HW = 1
        for d in shape[2:]:
            HW = int(d) * HW
        num_planes = B * C

        out = torch.empty_like(x)

        INNER_BLOCK = 1024
        if HW > 0 and (HW % INNER_BLOCK) == 0 and HW <= INNER_BLOCK:
            tiles_per_plane = 1
        else:
            tiles_per_plane = (int(HW) + INNER_BLOCK - 1) // INNER_BLOCK
        total_ptiles = num_planes * tiles_per_plane

        # fixed persistent grid capped at 256 programs; total_ptiles for this
        # workload is far below the 65535 program ceiling either way.
        if total_ptiles <= 0:
            grid0 = 1
        elif total_ptiles <= 256:
            grid0 = int(total_ptiles)
        else:
            grid0 = 256

        _sub_clamp_acos_kernel[(grid0,)](
            x, sv, out,
            num_planes, HW, C, tiles_per_plane,
            self.acos_min, self.acos_max,
            INNER_BLOCK=INNER_BLOCK,
        )
        return out
