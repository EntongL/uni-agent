import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dim1_max_scale_kernel(x_ptr, out_ptr, B, C, H, W, s,
                           HW, NPROG,
                           NW: tl.constexpr):
    # One program handles NW contiguous (h,w) positions inside one (b,c) plane.
    # Each channel's NW-vector is loaded directly from x_ptr (never adding two
    # pointers), reduced over the channel axis, and scaled by x*s*max.
    pid = tl.program_id(0)
    hw_per_plane = (NPROG // B) // C
    hw_tile = pid % hw_per_plane
    plane = pid // hw_per_plane
    b = plane // C
    c = plane % C
    pos0 = hw_tile * NW
    baseoff = b * C * HW + c * HW + pos0
    offs = pos0 + tl.arange(0, NW)

    # per-(h,w) max over the channel (dim 1) axis, as a vector [NW]
    m = tl.full((NW,), float('-inf'), dtype=tl.float32)
    for ci in range(C):
        xv = tl.load(x_ptr + baseoff + ci * HW + offs).to(tl.float32)
        m = tl.maximum(m, xv)

    # scale each channel's tile by the same (h,w) max and write out
    for ci in range(C):
        xv = tl.load(x_ptr + baseoff + ci * HW + offs).to(tl.float32)
        yv = xv * (s * m)
        tl.store(out_ptr + baseoff + ci * HW + offs, yv.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        # Choose NW (multiple of 16, power-of-2) so the launch grid stays
        # below 65535 programs.  NW is kept small so the per-core workload
        # (coreDim) stays small too.
        NW = 16
        while B * C * ((HW + NW - 1) // NW) > 65535:
            NW *= 2
        hw_tiles = (HW + NW - 1) // NW
        NPROG = B * C * hw_tiles
        _dim1_max_scale_kernel[(NPROG,)](
            x, out, B, C, H, W, float(self.scaling_factor),
            HW, NPROG, NW=NW)
        return out
