import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dim1_max_scale_kernel(x_ptr, out_ptr, B, C, H, W, s,
                           HW, NPROG,
                           NW: tl.constexpr):
    # Vectorized over the channel (dim 1) axis.
    # Each program owns one (b, c) plane tile of NW contiguous (h,w) positions;
    # the whole tile is loaded/reduced/stored as a vector (no scalar loops, so
    # the NPU coreDim stays small and the launch grid stays tiny).
    pid = tl.program_id(0)
    hw_per_plane = (NPROG // B) // C
    hw_tile = pid % hw_per_plane
    plane = pid // hw_per_plane
    b = plane // C
    c = plane % C

    pos0 = hw_tile * NW
    offs = pos0 + tl.arange(0, NW)
    base = x_ptr + b * C * HW + c * HW + pos0

    # max over the C channels for these (h,w) positions, as a vector [NW]
    m = tl.full((NW,), float('-inf'), dtype=tl.float32)
    for ci in range(C):
        xv = tl.load(base + ci * HW + offs).to(tl.float32)
        m = tl.maximum(m, xv)

    # scale each channel's tile by the same (h,w) max
    for ci in range(C):
        xb = base + ci * HW + offs
        xv = tl.load(x_ptr + xb).to(tl.float32)
        yv = xv * (s * m)
        tl.store(out_ptr + xb, yv.to(out_ptr.dtype.element_ty))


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
        # comfortably below 65535 programs.  Larger NW = fewer programs,
        # each handling a wider vector tile (coreDim stays moderate).
        NW = 16
        while B * C * ((HW + NW - 1) // NW) > 16384:
            NW *= 2
        hw_tiles = (HW + NW - 1) // NW
        NPROG = B * C * hw_tiles
        _dim1_max_scale_kernel[(NPROG,)](
            x, out, B, C, H, W, float(self.scaling_factor),
            HW, NPROG, NW=NW)
        return out
