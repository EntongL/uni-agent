import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr,
                        B, C, W,
                        nBC, nT,
                        TILE: tl.constexpr):
    start = tl.program_id(0)
    npg = tl.num_programs(0)
    off = tl.arange(0, TILE)

    for i in range(start, nBC * nT, npg):
        bc = i // nT
        t = i % nT
        b = bc // C
        c = bc % C

        base = (b * C + c) * W
        s = t * TILE + off
        in_bounds = s < W
        row = tl.where(in_bounds, base + s, 0)

        vals = tl.load(x_ptr + row, mask=in_bounds, other=float('-inf'))
        m = tl.max(vals, 0)
        sig = tl.sigmoid(m)

        out_off = (b * C + c) * W + s
        tl.store(out_ptr + out_off, sig, mask=in_bounds)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, 1, C, W), dtype=x.dtype, device=x.device)
        TILE = 128
        nT = triton.cdiv(W, TILE)
        nBC = B * C
        grid = (256,)
        _max_sigmoid_kernel[grid](x, out, B, C, W, nBC, nT, TILE=TILE)
        return out
