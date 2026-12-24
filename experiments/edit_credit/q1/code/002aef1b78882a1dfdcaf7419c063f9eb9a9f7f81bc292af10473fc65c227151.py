import torch
from torch import nn
import triton
import triton.language as tl


@triton.jit
def _roll_compute(X, Out, H, W, sh, sw, BLOCK: tl.constexpr):
    # Each program handles one (nc) slice's HxW plane
    # Grid: (N*C, )
    nc = tl.program_id(0)
    hw = H * W
    base = nc * hw

    # Process the HxW plane in tiles
    # For each (h, w) in the plane:
    #   out[base + h*W + w] = X[base + ((h-sh+H)%H)*W + ((w-sw+W)%W)]

    # Tile over h dimension
    for h0 in range(0, H, BLOCK):
        h_offs = h0 + tl.arange(0, BLOCK)
        h_mask = h_offs < H
        # For each h in this tile, we need to read the entire row from source
        # src_h = (h - sh + H) % H
        src_h = (h_offs - sh + H) % H

        # Now for each w in [0, W):
        # src_w = (w - sw + W) % W
        # This is a 1D roll of the row
        # We can do this in tiles of W
        for w0 in range(0, W, BLOCK):
            w_offs = w0 + tl.arange(0, BLOCK)
            w_mask = w_offs < W
            src_w = (w_offs - sw + W) % W

            # Load: X[base + src_h * W + src_w] for each (h, w) pair
            # This is a 2D gather: (BLOCK_h, BLOCK_w)
            # src_idx = src_h[:, None] * W + src_w[None, :]
            # But we need to mask both dimensions

            # Actually, let's simplify: since W=224 and BLOCK=224,
            # we can process the entire row at once
            pass

    # Simpler approach: just do the entire HxW plane as a 1D operation
    # Flatten the HxW plane and compute source indices
    for t0 in range(0, hw, BLOCK):
        offs = t0 + tl.arange(0, BLOCK)
        mask = offs < hw
        h = offs // W
        w = offs % W
        src_h = (h - sh + H) % H
        src_w = (w - sw + W) % W
        src_idx = base + src_h * W + src_w
        v = tl.load(X + src_idx, mask=mask, other=0.0)
        tl.store(Out + base + offs, v, mask=mask)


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
        grid = (N * C,)
        _roll_compute[grid](x, out, H, W, sh, sw, BLOCK=224)
        return out
