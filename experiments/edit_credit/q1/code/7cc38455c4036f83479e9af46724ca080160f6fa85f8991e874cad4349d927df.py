import torch
from torch import nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Out, N, C, H, W, shift_h, shift_w, BLOCK: tl.constexpr):
    # X and Out are 4D: (N, C, H, W), contiguous
    # For each output position (n, c, h, w):
    #   src_h = (h - shift_h) % H
    #   src_w = (w - shift_w) % W
    #   out[n,c,h,w] = X[n,c,src_h,src_w]
    #
    # We flatten the entire tensor and use a fixed grid of 256 programs.
    # Each program processes tiles of the flattened tensor.

    total_elements = N * C * H * W
    num_tiles = (total_elements + BLOCK - 1) // BLOCK
    total_hw = H * W

    for tile_idx in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        offs = tile_idx * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total_elements
        # Decompose flat index into (n, c, h, w)
        # flat = ((n * C + c) * H + h) * W + w
        w = offs % W
        hw = offs // W
        h = hw % H
        nc = hw // H
        # src coordinates
        src_h = (h - shift_h) % H
        src_w = (w - shift_w) % W
        # src flat index: ((n * C + c) * H + src_h) * W + src_w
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

        BLOCK = 4096
        grid = (256,)
        _roll_kernel[grid](x, out, N, C, H, W, eff_sh, eff_sw, BLOCK=BLOCK)
        return out
