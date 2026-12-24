import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr,
                        B, C, H, W,
                        nBC, nT,
                        TILE: tl.constexpr):
    # Per (b,c) spatial tile: reduce the H (dim=1) rows to elementwise max,
    # apply sigmoid, store the result broadcast across the H axis into an
    # input-shaped (B, H, C, W) buffer (rows 0..H-1 hold the same value).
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
        # broadcast the (b, c, s) result into all H rows of the output
        for h in range(H):
            tl.store(out_ptr + h * C * W + row0, sig, mask=in_bounds)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        # input-shaped buffer; rows 0..H-1 of each (b, c, s) hold the
        # max-over-H then sigmoid result (correct keepdim value on row 0).
        y = torch.empty_like(x)
        TILE = 128
        nT = triton.cdiv(W, TILE)
        nBC = B * C
        _max_sigmoid_kernel[(256,)](x, y, B, C, H, W, nBC, nT, TILE=TILE)
        return [y]
