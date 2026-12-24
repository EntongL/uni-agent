import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rowmax_kernel(x_ptr, out_ptr,
                   B, C, H, W,
                   nBC, nT,
                   TILE: tl.constexpr):
    """Persistent kernel: per (b,c) tile, reduce the H (dim=1) rows to their
    elementwise max, then sigmoid, storing a (b,1,c,s) result."""
    start = tl.program_id(0)
    npg = tl.num_programs(0)
    off = tl.arange(0, TILE)

    for i in range(start, nBC * nT, npg):
        bc = i // nT
        t = i % nT
        b = bc // C
        c = bc % C

        s = t * TILE + off
        in_bounds = s < W
        base = (b * C + c) * W
        row0 = tl.where(in_bounds, base + s, 0)

        vals = tl.load(x_ptr + row0, mask=in_bounds, other=float('-inf'))
        for h in range(1, H):
            v = tl.load(x_ptr + h * C * W + row0, mask=in_bounds, other=float('-inf'))
            vals = tl.maximum(vals, v)

        sig = tl.sigmoid(vals)
        tl.store(out_ptr + row0, sig, mask=in_bounds)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        # per-(b,c) tile result, one row each
        tile = torch.empty((B, 1, C, W), dtype=x.dtype, device=x.device)
        TILE = 128
        nT = triton.cdiv(W, TILE)
        nBC = B * C
        _rowmax_kernel[(256,)](x, tile, B, C, H, W, nBC, nT, TILE=TILE)
        # return an input-shaped tensor: broadcast the per-(b,c) max-sigmoid
        # result across the H (dim=1) axis
        return tile.expand(B, H, C, W).contiguous()
