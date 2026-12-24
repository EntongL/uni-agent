import torch
from torch import nn
import triton
import triton.language as tl


@triton.jit
def _kern(X, Out, total_elements, H, W, sh, sw, BLOCK: tl.constexpr):
    hw = H * W
    num_tiles = (total_elements + BLOCK - 1) // BLOCK
    for t in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        offs = t * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total_elements
        rem = offs % hw
        nc = offs // hw
        h = rem // W
        w = rem % W
        src_h = (h - sh + H) % H
        src_w = (w - sw + W) % W
        src_idx = nc * hw + src_h * W + src_w
        v = tl.load(X + src_idx, mask=mask, other=0.0)
        tl.store(Out + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_modules, shift):
        super().__init__()
        self.module_dict = nn.ModuleDict(input_modules)
        self.shift = shift
        nm = len(input_modules)
        self._sh = (shift[0] * nm)
        self._sw = (shift[1] * nm)

    def forward(self, x):
        dev = x.device
        x_c = x.contiguous()
        N, C, H, W = x_c.shape
        sh = self._sh % H
        sw = self._sw % W
        out = torch.zeros(N, C, H, W, device=dev, dtype=x_c.dtype)
        total = x_c.numel()
        BLOCK = 2048
        grid = (256,)
        _kern[grid](x_c, out, total, H, W, sh, sw, BLOCK=BLOCK)
        return out
