import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(
    X,
    Out,
    n_half,
    c1,
    c2,
    total,
    TILE: tl.constexpr,
):
    # Fixed grid of 256 programs; each loops tiles with tl.program_id / num_programs.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for start in range(pid * TILE, total, nprog * TILE):
        idx = start + tl.arange(0, TILE)
        mask = idx < total
        v1 = tl.load(X + idx * c1, mask=mask)
        v2 = tl.load(X + idx * c2, mask=mask)
        g = tl.sigmoid(v2)
        tl.store(Out + idx * c2, v1 * g, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.in_channels = in_channels
        self.dim = dim

    def forward(self, x1, x2):
        dim = self.dim
        out = torch.empty_like(x1)
        TILE = 1024

        if dim == 0:
            # x: [B, C*2, H, W]; split along C*2 (axis 1)
            B, C2, H, W = x1.shape
            n_half = C2 // 2
            c1 = C2 * H * W
            c2 = n_half * H * W
            total = B * n_half * H * W
            grid = (256,)
            _glu_kernel[grid](x1, out, n_half, c1, c2, total, TILE=TILE)
            return out

        # dim == 1 (reference case): split along axis 1, output has 2*C
        B, C2, H, W = x1.shape
        n_half = C2 // 2
        c1 = C2 * H * W
        c2 = n_half * H * W
        total = B * n_half * H * W
        grid = (256,)
        _glu_kernel[grid](x1, out, n_half, c1, c2, total, TILE=TILE)
        return out
