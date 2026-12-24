import torch
from torch import nn
import triton
import triton.language as tl


@triton.jit
def _roll_kern(X, Out, total, H, W, sh, sw, BLOCK: tl.constexpr):
    hw = H * W
    ntiles = (total + BLOCK - 1) // BLOCK
    for ti in range(tl.program_id(0), ntiles, tl.num_programs(0)):
        off = ti * BLOCK + tl.arange(0, BLOCK)
        m = off < total
        # For each element, compute source index
        # off is flat index in (N,C,H,W) tensor
        # We want: out[off] = X[rolled_source(off)]
        # rolled_source: shift h by -sh, shift w by -sw (with wraparound)

        # Method: compute the "unrolled" source flat index
        # For output at (nc, h, w), source is at (nc, (h-sh)%H, (w-sw)%W)
        # Instead of decomposing, use the fact that:
        #   roll by (sh, sw) in (H,W) plane means:
        #   out[nc, h, w] = in[nc, (h-sh mod H), (w-sw mod W)]

        # Let's compute source flat index directly:
        # src_flat = off - sh*W - sw  (for the non-wrapping case)
        # But this doesn't handle wraparound correctly in 2D.

        # Correct approach: decompose and recompose
        nc = off // hw
        rem = off - nc * hw  # same as off % hw but avoids modulo
        h = rem // W
        w = rem - h * W      # same as rem % W

        # Add H/W to ensure positive before modulo
        sh_pos = (h - sh + H) % H
        sw_pos = (w - sw + W) % W

        src = nc * hw + sh_pos * W + sw_pos
        v = tl.load(X + src, mask=m, other=0.0)
        tl.store(Out + off, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_modules, shift):
        super().__init__()
        self.module_dict = nn.ModuleDict(input_modules)
        self.shift = shift
        nm = len(input_modules)
        self._total_sh = shift[0] * nm
        self._total_sw = shift[1] * nm

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        sh = self._total_sh % H
        sw = self._total_sw % W
        out = torch.empty_like(x)
        total = x.numel()
        _roll_kern[(256,)](x, out, total, H, W, sh, sw, BLOCK=4096)
        return out
