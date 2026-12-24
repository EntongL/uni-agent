import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _inter2x2_logical_not_kernel(
    x_ptr,
    out_ptr,
    H, W,
    H2, W2,
    BLOCK_NH: tl.constexpr,
    BLOCK_MW: tl.constexpr,
):
    # pid enumerates every (plane, nh-tile, mw-tile); the tile covers one full
    # even/odd expansion block (2*BLOCK_NH x 2*BLOCK_MW output cells).
    pid = tl.program_id(0)
    tile = tl.cast(pid, tl.int64) * (2 * BLOCK_NH * 2 * BLOCK_MW)
    base = x_ptr + tile
    obase = out_ptr + tile

    n0 = tl.arange(0, BLOCK_NH)
    m0 = tl.arange(0, BLOCK_MW)

    # even output rows: (h2,h2+1); odd output rows: (h2+1,h2+2)
    h00 = 2 * n0
    h01 = h00 + 1
    # even output cols: (w2,w2+1); odd output cols: (w2+1,w2+2)
    w00 = 2 * m0
    w01 = w00 + 1

    v00 = tl.load(base + h00 * W + w00)
    v01 = tl.load(base + h00 * W + w01)
    v10 = tl.load(base + h01 * W + w00)
    v11 = tl.load(base + h01 * W + w01)

    a = (v00 + 3.0 * v01) / 4.0
    b = (v00 + 3.0 * v11) / 4.0
    c = (v10 + 3.0 * v01) / 4.0
    d = (v10 + 3.0 * v11) / 4.0

    tl.store(obase + h00 * W2 + w00, a < 0.0)
    tl.store(obase + h00 * W2 + w01, b < 0.0)
    tl.store(obase + h01 * W2 + w00, c < 0.0)
    tl.store(obase + h01 * W2 + w01, d < 0.0)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        if x.numel() == 0:
            return torch.logical_not(x)

        N, C, H, W = x.shape
        sf = float(self.scale_factor)
        H2 = int(round(H * sf))
        W2 = int(round(W * sf))
        x2d = x.contiguous().reshape(N * C, H, W)
        out = torch.empty((N, C, H2, W2), dtype=torch.bool, device=x.device)
        out3 = out.view(N * C, H2, W2)

        BNH = 8
        BMW = 32
        assert (H2 % (2 * BNH)) == 0, "H2 not multiple of 2*BNH"
        assert (W2 % (2 * BMW)) == 0, "W2 not multiple of 2*BMW"
        NH = H2 // (2 * BNH)
        NMW = W2 // (2 * BMW)
        grid = (N * C * NH * NMW,)
        _inter2x2_logical_not_kernel[grid](
            x2d, out3,
            H, W, H2, W2,
            BLOCK_NH=BNH, BLOCK_MW=BMW,
        )
        return out
