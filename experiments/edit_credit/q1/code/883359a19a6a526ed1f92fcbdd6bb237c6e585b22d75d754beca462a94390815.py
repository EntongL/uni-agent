import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr,
                        B, C, H, W,
                        TILE: tl.constexpr):
    # pid0 -> batch b
    # pid1 -> channel c
    # pid2 -> spatial tile index t
    b = tl.program_id(0)
    c = tl.program_id(1)
    t = tl.program_id(2)

    # spatial base offset: (b, 0, c, s) with s = t*TILE + off
    base = b * C * H * W + c * W
    off = t * TILE + tl.arange(0, TILE)
    s = off  # spatial index within [0, W)
    in_bounds = s < W
    row = tl.where(in_bounds, base + s, 0)

    vals = tl.load(x_ptr + row, mask=in_bounds, other=float('-inf'))
    m = tl.max(vals, 0)
    sig = tl.sigmoid(m)

    # out (b, 1, c, s) contiguous
    out_off = (b * C * H * W + c * W + s)
    tl.store(out_ptr + out_off, sig, mask=in_bounds)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, 1, C, W), dtype=x.dtype, device=x.device)
        TILE = 128
        grid = (B, C, triton.cdiv(W, TILE))
        _max_sigmoid_kernel[grid](x, out, B, C, H, W, TILE=TILE)
        return out
