import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(src, dst, B, H, W, SB, SH, TILE: tl.constexpr):
    total = B * H * W
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    stride = total // nprog
    base = pid * stride
    for idx in range(base, base + stride, TILE):
        offs = idx + tl.arange(0, TILE)
        lin = offs
        k = lin % W
        tmp = lin // W
        j = tmp % H
        i = tmp // H
        si = (i - SB) % B
        sj = (j - SH) % H
        sidx = (si * H + sj) * W + k
        val = tl.load(src + sidx)
        tl.store(dst + lin, val)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        out = torch.empty_like(x)
        B, H, W = x.shape
        sb, sh = self.shift
        _roll_kernel[(256,)](x, out, B, H, W, sb, sh, TILE=8192, num_warps=8)
        return out
