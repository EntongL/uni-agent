import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tile_loop(X, Y, B, H, W, SH, SW, N, TILE: tl.constexpr):
    base = tl.program_id(0)
    NPG = tl.num_programs(0)
    offs = tl.arange(0, TILE)
    HW = H * W
    for start in tl.range(0, N, NPG * TILE):
        o = base * TILE + start + offs
        m = o < N
        b = o // HW
        r = o - b * HW
        h = r // W
        w = r - h * W
        sb = (b - SH) % B
        sb = tl.where(sb < 0, sb + B, sb)
        sh = (h - SW) % H
        sh = tl.where(sh < 0, sh + H, sh)
        s = sb * HW + sh * W + w
        v = tl.load(X + s, mask=m)
        tl.store(Y + o, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        sh, sw = self.shift
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)
        n = B * H * W
        TILE = 1024
        _roll_tile_loop[(256,)](x, out, B, H, W, sh, sw, n, TILE=TILE)
        return out
