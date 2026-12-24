import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_maxpool_kernel(x_ptr, out_ptr, N, C, H, W,
                         BLOCK: tl.constexpr):
    # Each program handles a 1D block of output elements for a fixed (n, c) plane.
    # Output plane shape: (OH, OW) with OH=H//2, OW=W//2.
    pid = tl.program_id(0)
    plane = tl.program_id(1)
    n = plane // C
    c = plane % C

    OH = H // 2
    OW = W // 2

    base = x_ptr + (n * C + c) * H * W
    out_base = out_ptr + (n * C + c) * OH * OW

    # linear index range for this program over the output plane
    start = pid * BLOCK
    offs = start + tl.arange(0, BLOCK)
    total = OH * OW
    mask = offs < total
    oh = offs // OW
    ow = offs % OW

    # input 2x2 window top-left at (2*oh, 2*ow)
    ih0 = 2 * oh
    iw0 = 2 * ow
    v00 = tl.load(base + ih0 * W + iw0, mask=mask, other=float('-inf'))
    v01 = tl.load(base + ih0 * W + (iw0 + 1), mask=mask, other=float('-inf'))
    v10 = tl.load(base + (ih0 + 1) * W + iw0, mask=mask, other=float('-inf'))
    v11 = tl.load(base + (ih0 + 1) * W + (iw0 + 1), mask=mask, other=float('-inf'))
    pooled = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))
    pooled = tl.maximum((pooled - 0.5) * 2.0, 0.0)
    tl.store(out_base + offs, pooled, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, C, H // 2, W // 2), dtype=x.dtype, device=x.device)
        OH = H // 2
        OW = W // 2
        BLOCK = 1024
        per_plane = (OH * OW + BLOCK - 1) // BLOCK
        grid = (per_plane, N * C)
        _relu_maxpool_kernel[grid](x, out, N, C, H, W, BLOCK=BLOCK)
        return out
