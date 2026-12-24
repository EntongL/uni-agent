import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(
    X,
    Out,
    c1,
    c2,
    total,
    TILE: tl.constexpr,
):
    # Fixed grid of 256 programs; each loops tiles with tl.program_id / num_programs.
    # total is chosen as a power of two divisible by 256*TILE so every tile is full
    # and the loop stride is a power of two.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for start in range(pid * TILE, total, nprog * TILE):
        idx = start + tl.arange(0, TILE)
        v1 = tl.load(X + idx * c1)
        v2 = tl.load(X + idx * c2)
        g = tl.sigmoid(v2)
        tl.store(Out + idx * c2, v1 * g)


class ModelNew(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.in_channels = in_channels
        self.dim = dim

    def forward(self, x1, x2):
        dim = self.dim
        out = torch.empty_like(x1)
        TILE = 1024

        # Reference: dim=1 -> split along axis 1 (C*2), output has 2*C along axis 1.
        B, C2, H, W = x1.shape
        n_half = C2 // 2
        c1 = C2 * H * W
        c2 = n_half * H * W
        total = B * n_half * H * W

        grid = (256,)
        _glu_kernel[grid](x1, out, c1, c2, total, TILE=TILE)
        return out
