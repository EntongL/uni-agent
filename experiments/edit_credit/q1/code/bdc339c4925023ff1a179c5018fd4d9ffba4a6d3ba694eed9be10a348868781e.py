import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_flat(src, dst, total_elements, SB, SH, H, W, B, TILE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    chunk = total_elements // nprog
    start = pid * chunk
    for idx in range(start, start + chunk, TILE):
        offs = idx + tl.arange(0, TILE)
        lin = offs
        k = lin % W
        tmp = lin // W
        j = tmp % H
        i = tmp // H
        si = (i - SB + B) % B
        sj = (j - SH + H) % H
        sidx = (si * H + sj) * W + k
        val = tl.load(src + sidx)
        tl.store(dst + lin, val)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        out = x.clone()
        B, H, W = x.shape
        sb, sh = self.shift
        total = B * H * W
        _roll_flat[(256,)](x, out, total, sb, sh, H, W, B, TILE=2048, num_warps=8)
        return out
