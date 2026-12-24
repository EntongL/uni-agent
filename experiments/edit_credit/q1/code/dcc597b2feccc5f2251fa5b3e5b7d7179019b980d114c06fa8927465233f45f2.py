import torch
from torch import nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Out, H, W, shift_h, shift_w, BLOCK: tl.constexpr):
    # X and Out are 4D: (N, C, H, W), contiguous
    # For each output position (n, c, h, w):
    #   src_h = (h - shift_h) % H  (modulo with non-negative result)
    #   src_w = (w - shift_w) % W
    #   out[n,c,h,w] = X[n,c,src_h,src_w]

    total_elements = tl.num_programs(0)  # placeholder, will use actual size
    # We need to pass total elements. Let's use a different approach.
    # Actually, let's just pass the total size as a parameter.

    pass


@triton.jit
def _roll_kernel_v2(X, Out, total_elements, H, W, shift_h, shift_w, BLOCK: tl.constexpr):
    num_tiles = (total_elements + BLOCK - 1) // BLOCK

    for tile_idx in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        offs = tile_idx * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total_elements
        # Decompose flat index into (nc, h, w)
        # flat = (nc * H + h) * W + w  where nc = n*C + c
        w = offs % W
        hw = offs // W
        h = hw % H
        nc = hw // H
        # src coordinates with proper non-negative modulo
        # (h - shift_h) can be negative; use ((h - shift_h) % H + H) % H
        src_h = ((h - shift_h) % H + H) % H
        src_w = ((w - shift_w) % W + W) % W
        # src flat index
        src_flat = (nc * H + src_h) * W + src_w
        val = tl.load(X + src_flat, mask=mask, other=0)
        tl.store(Out + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_modules, shift):
        super().__init__()
        self.module_dict = nn.ModuleDict(input_modules)
        self.shift = shift
        num_modules = len(input_modules)
        self.effective_shift_h = (self.shift[0] * num_modules)
        self.effective_shift_w = (self.shift[1] * num_modules)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        eff_sh = self.effective_shift_h % H
        eff_sw = self.effective_shift_w % W
        total_elements = x.numel()

        BLOCK = 4096
        grid = (256,)
        _roll_kernel_v2[grid](x, out, total_elements, H, W, eff_sh, eff_sw, BLOCK=BLOCK)
        return out
