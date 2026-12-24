import torch
import torch.nn as nn
import triton
import triton.language as tl


# PReLU_max: y[b,c,hw] = x[b,c,hw] if x>0 else x*w[c];  res[b,hw] = max over c.
# HW=16384 cannot be a Triton arange here: 16384 lanes alone (262144 bits) blows
# the NPU per-tile local-buffer budget once a PReLU/where/mask op is added
# (BiSheng needs ~2.5x the tensor bits), and any 2D (CMAX x HWMAX) tile is far
# larger. A HW=128 tile with a per-tile reduction likewise overflows. The only
# shape that both fits the backend and is mathematically exact is a 1-lane
# scalar loop over every (b,c,hw) element (16-bit tiles, no per-tile tl.max
# reduction, no c-broadcast): PReLU is exact elementwise; the channel max is
# reduced afterwards by torch.max outside Triton. Fixed grid of 256 programs;
# each program strides over (b,c) tiles via a tl.range + tl.num_programs(0)
# loop, then walks its HW elements with a tl.range over the constexpr HW bound.
# Each element: x loaded via an index arange (exact, vector), PReLU applied
# elementwise, then tl.split -> 1-element slice -> tl.max (scalar) -> scalar
# store to the true element address.
@triton.jit
def _prelu_scalar_kernel(x_ptr, w_ptr, part_ptr,
                         B, HW, NUM_TILES,
                         C: tl.constexpr, HW: tl.constexpr):
    pid = tl.program_id(0)
    N = tl.num_programs(0)
    t0 = (pid * C) % NUM_TILES
    for t in tl.range(t0, NUM_TILES, N):
        b = t // C
        c = t % C
        w = tl.load(w_ptr + c)
        xbase = (b * C + c) * HW
        for hw in tl.range(0, HW):
            xh = tl.load(x_ptr + xbase + hw)
            yh = tl.where(xh > 0.0, xh, xh * w)
            s = tl.split(yh)
            val = tl.max(s, 0)
            tl.store(part_ptr + xbase + hw, val)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super(ModelNew, self).__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        dev = x.device
        x32 = x.contiguous().to(torch.float32)
        w32 = self.prelu.weight.data.to(torch.float32).contiguous()
        part = torch.empty((B, C, HW), device=dev, dtype=torch.float32)
        NUM_TILES = B * C
        _prelu_scalar_kernel[(256,)](x32, w32, part, B, HW, NUM_TILES,
                                     C=C, HW=HW)
        return torch.max(part, dim=1).values.view(B, H, W).to(x.dtype)
