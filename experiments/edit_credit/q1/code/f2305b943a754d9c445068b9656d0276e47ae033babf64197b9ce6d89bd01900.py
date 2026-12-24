import torch
from torch import nn
import triton
import triton.language as tl


@triton.jit
def _roll12_tile_kernel(X, Y,
                        s1_eff, s2_eff,
                        C, H, W,
                        HW, CHW,
                        NELEM,
                        TILES_PER_PROG,
                        BLOCK_SIZE: tl.constexpr):
    # Fixed grid of 256 programs; each loops tiles with stride num_programs(0).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    Wloc = W
    Hloc = H
    Cloc = C
    HWloc = HW
    CHWloc = CHW

    # This program owns tiles [pid, pid+nprog, pid+2*nprog, ...] up to TILES_PER_PROG tiles.
    # Precompute per-tile base offset.
    for it in tl.range(0, TILES_PER_PROG):
        tile_idx = pid + it * nprog
        offs = tile_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < NELEM

        w = offs % Wloc
        t1 = offs // Wloc
        h = t1 % Hloc
        t2 = t1 // Hloc
        c = t2 % Cloc
        b = t2 // Cloc

        sc = (c - s1_eff) % Cloc
        sh = (h - s2_eff) % Hloc

        src = b * CHWloc + sc * HWloc + sh * Wloc + w
        val = tl.load(X + src, mask=mask)
        tl.store(Y + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_modules, shift):
        super().__init__()
        self.module_dict = nn.ModuleDict(input_modules)
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        shp = x.shape
        B = shp[0]
        C = shp[1]
        H = shp[2]
        W = shp[3]
        HW = H * W
        CHW = C * HW
        NELEM = B * CHW

        N = len(self.module_dict)
        # forward applies torch.roll(x, shifts=self.shift, dims=(1,2)) once per module;
        # cyclic rolls compose additively, so N of them == one roll by N*shift.
        s1_eff = (self.shift[0] * N)
        s2_eff = (self.shift[1] * N)

        y = torch.empty_like(x)

        BLOCK_SIZE = 1024
        total_tiles = (NELEM + BLOCK_SIZE - 1) // BLOCK_SIZE
        GRID = 256
        tiles_per_prog = (total_tiles + GRID - 1) // GRID
        _roll12_tile_kernel[(GRID,)](
            x, y, s1_eff, s2_eff,
            C, H, W, HW, CHW, NELEM,
            tiles_per_prog, BLOCK_SIZE,
        )
        return y
