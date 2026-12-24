import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice as _tld


# Operator (reference Model.forward):
#   x         : (B, C, H, W) contiguous float32
#   sub_value : (C, 1, 1) contiguous float32, broadcasts over B,H,W per channel
#   out[b,c,h,w] = acos( clamp( x[b,c,h,w] - sub_value[c,0,0], acos_min, acos_max ) )
#
# Contiguous (B,C,H,W) buffer split into (B*C) channel-planes. Plane p = b*C+c
# occupies flat offsets [p*HW, (p+1)*HW), HW=H*W, scalar subtract = sv flat[c=p%C].
# Work flattened to plane-tiles; fixed persistent grid strides over them. sv read
# by SCALAR load (no vector gather). Tile body inlined in while loop.


@triton.jit
def _sub_clamp_acos_plane_kernel(
    x_ptr,
    sv_ptr,
    out_ptr,
    num_planes,         # int B*C
    HW_i,               # int H*W
    C_i,                # int C
    tiles_per_plane,    # int cdiv(HW, IB)
    ACOS_MIN,
    ACOS_MAX,
    IB: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total_ptiles = num_planes * tiles_per_plane

    q = pid
    while q < total_ptiles:
        plane = q // tiles_per_plane
        ipt = q % tiles_per_plane
        c = plane % C_i
        sv_scalar = tl.load(sv_ptr + c)
        plane0 = plane * HW_i
        offs = plane0 + ipt * IB + tl.arange(0, IB)
        inplane = offs - plane0
        mask = inplane < HW_i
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

        shp = x.shape
        B = int(shp[0])
        C = int(shp[1])
        HW = 1
        for d in shp[2:]:
            HW = HW * int(d)
        num_planes = B * C

        out = torch.empty_like(x)

        IB = 1024
        if HW >= IB and (HW % IB) == 0:
            tpp = HW // IB
        else:
            tpp = (HW + IB - 1) // IB
        total_ptiles = num_planes * tpp

        if total_ptiles <= 0:
            grid0 = 1
        elif total_ptiles <= 256:
            grid0 = int(total_ptiles)
        else:
            grid0 = 256

        _sub_clamp_acos_plane_kernel[(grid0,)](
            x, sv, out,
            num_planes, HW, C, tpp,
            self.acos_min, self.acos_max,
            IB=IB,
        )
        return out
