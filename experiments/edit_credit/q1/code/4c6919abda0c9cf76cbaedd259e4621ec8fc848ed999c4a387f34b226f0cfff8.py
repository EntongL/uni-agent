import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_cat_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    d0, d1, d2, d3,
    half,
    BLOCK: tl.constexpr,
):
    # d1 = in_channels*2 (the GLU split / cat dim). out has dim1 = 2*d1.
    # Fixed grid of 256 programs looping tiles via tl.num_programs(0).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = d0 * d1 * d2 * d3
    for start in range(0, total, nprog * BLOCK):
        offs = start + pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        # Decompose linear offset into (d0, d1, d2, d3); d3 fastest.
        d3i = offs % d3
        t = offs // d3
        d2i = t % d2
        t = t // d2
        d1i = t % d1
        d0i = t // d1
        gate = d1i < half
        # x1/x2 share identical shape, so the same linear offset indexes both.
        g1 = tl.load(x1_ptr + offs, mask=mask)
        v1 = tl.load(x1_ptr + offs + half, mask=mask)
        h1 = g1 * tl.sigmoid(g1) * v1
        g2 = tl.load(x2_ptr + offs, mask=mask)
        v2 = tl.load(x2_ptr + offs + half, mask=mask)
        h2 = g2 * tl.sigmoid(g2) * v2
        # Output linear offset: dim1 = 2*d1; x1 occupies [0,d1), x2 occupies [d1,2*d1).
        o1 = offs + d1i * half
        o2 = offs + d1i * half + d1 * d2 * d3
        tl.store(out_ptr + o1, tl.where(gate, h1, 0.0), mask=mask)
        tl.store(out_ptr + o2, tl.where(gate, h2, 0.0), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.in_channels = in_channels
        self.dim = dim

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        shape = list(x1.shape)
        half = shape[self.dim] // 2
        out = torch.empty(shape, device=x1.device, dtype=x1.dtype)
        # Pad shape to 4 dims for the kernel.
        dims = shape + [1] * (4 - len(shape))
        d0, d1, d2, d3 = dims
        _glu_cat_kernel[(256,)](
            x1, x2, out, d0, d1, d2, d3, half,
            BLOCK=1024,
        )
        return out
