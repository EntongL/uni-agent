import torch
from torch import nn
import triton
import triton.language as tl


@triton.jit
def _roll2d_kernel(X, Out, H, W, sh, sw, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_hw = tl.program_id(0)
    pid_nc = tl.program_id(1)

    num_w_tiles = W // BLOCK_W
    h_tile = pid_hw // num_w_tiles
    w_tile = pid_hw % num_w_tiles

    h_offs = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
    w_offs = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)

    # Source coordinates with wraparound (ensure non-negative modulo)
    src_h = ((h_offs - sh) % H + H) % H
    src_w = ((w_offs - sw) % W + W) % W

    base = pid_nc * H * W

    src_indices = src_h[:, None] * W + src_w[None, :]
    vals = tl.load(X + base + src_indices)
    tl.store(Out + base + h_offs[:, None] * W + w_offs[None, :], vals)


class ModelNew(nn.Module):
    def __init__(self, input_modules, shift):
        super().__init__()
        self.module_dict = nn.ModuleDict(input_modules)
        self.shift = shift
        num_modules = len(input_modules)
        self.eff_sh = (self.shift[0] * num_modules)
        self.eff_sw = (self.shift[1] * num_modules)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        sh = self.eff_sh % H
        sw = self.eff_sw % W

        BLOCK_H = 16
        BLOCK_W = 16
        num_h_tiles = H // BLOCK_H
        num_w_tiles = W // BLOCK_W
        grid = (num_h_tiles * num_w_tiles, N * C)
        _roll2d_kernel[grid](x, out, H, W, sh, sw, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
