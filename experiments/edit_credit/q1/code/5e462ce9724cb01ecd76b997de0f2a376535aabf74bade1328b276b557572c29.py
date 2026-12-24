import torch
from torch import nn
import triton
import triton.language as tl


@triton.jit
def _roll_nd_kernel(
    Xp, Op,
    iB, iC, iH, iW,
    sC, sH,
    # dims being rolled are (1,2) -> channel and height
    BLOCK_C: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Each program handles one (b, w) and a tile over (c, h) output block.
    pid_ch = tl.program_id(0)
    pid_bw = tl.program_id(1)

    # Decompose pid_bw into (b, w)
    nW = iW
    b = pid_bw // nW
    w = pid_bw % nW

    # Determine which (c,h) tile this program covers.
    # We linearize (c,h) into tiles of BLOCK_C x BLOCK_H.
    nCT = tl.cdiv(iC, BLOCK_C)
    pid_c = pid_ch % nCT
    # remaining encodes h-tile index; but we need full (c,h) coverage.
    # Simpler: treat pid_ch as linear index over all (c,h) elements grouped by W? No.

    # Let's instead make grid over (c_tile, h_tile, b, w) using 2D with packed id.
    # Recompute: we will actually use a different decomposition below via caller grid.
    # Here pid_ch packs (c_tile, h_tile).
    nHT = tl.cdiv(iH, BLOCK_H)
    ct = pid_ch // nHT
    ht = pid_ch % nHT

    c0 = ct * BLOCK_C
    h0 = ht * BLOCK_H

    oc = c0 + tl.arange(0, BLOCK_C)
    oh = h0 + tl.arange(0, BLOCK_H)
    ow = w  # scalar

    mask_c = oc < iC
    mask_h = oh < iH
    mask2d = mask_c[:, None] & mask_h[None, :]

    # source index: src = (dst - shift) % size
    sc = (oc - sC) % iC
    sh = (oh - sH) % iH

    # load x[b, sc, sh, w]
    # base offset for (b, :, :, w): b*(C*H*W) + ... + w
    # offset = b*C*H*W + c*H*W + h*W + w
    base_b = b * (iC * iH * iW)
    # vectorized: for each (oc,oh) element we need scalar sc,sh.
    # Build full offset tile: shape (BLOCK_C, BLOCK_H)
    off = base_b + sc[:, None] * (iH * iW) + sh[None, :] * iW + ow
    x = tl.load(Xp + off, mask=mask2d, other=0.0)
    tl.store(Op + off, x, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_modules, shift):
        super().__init__()
        self.module_dict = nn.ModuleDict(input_modules)
        self.shift = shift
        # Number of sequential roll applications equals number of modules.
        self._n_mod = len(input_modules)

    def forward(self, x):
        N = self._n_mod
        s1 = self.shift[0] if isinstance(self.shift, (tuple, list)) else self.shift
        s2 = self.shift[1] if isinstance(self.shift, (tuple, list)) else 0
        # Effective cumulative shift after N sequential torch.roll by (s1,s2) on dims (1,2).
        eff1 = (N * s1)
        eff2 = (N * s2)

        x = x.contiguous()
        shp = x.shape
        # Support arbitrary leading batch dims by flattening to 4D (B, C, H, W)
        # Reference expects 4D (N,C,H,W). Keep general: treat as 4D.
        if x.dim() == 4:
            B, C, H, W = shp
        else:
            # Fallback flatten leading dims into batch
            lead = 1
            for d in shp[:-3]:
                lead *= d
            B = lead
            C, H, W = shp[-3], shp[-2], shp[-1]
            x4 = x.reshape(B, C, H, W)
        out = torch.empty_like(x4)

        # Choose block sizes; keep total programs modest.
        BC = 4
        BH = 4
        BW_pack = 1  # we handle w as scalar per program; grid dim1 = B*W

        nCT = triton.cdiv(C, BC)
        nHT = triton.cdiv(H, BH)
        grid0 = nCT * nHT
        grid1 = B * W

        _roll_nd_kernel[(grid0, grid1)](
            x4, out,
            B, C, H, W,
            eff1 % C, eff2 % H,
            BLOCK_C=BC, BLOCK_H=BH, BLOCK_W=1,
        )
        if x.dim() == 4:
            return out
        return out.reshape(shp)


# Provide reference-style init inputs for standalone tooling (not used by evaluator).
def get_inputs():
    return [torch.randn(1, 3, 224, 224)]


def get_init_inputs():
    input_modules = {
        "conv1": nn.Conv2d(3, 64, kernel_size=3, padding=1),
        "pool1": nn.MaxPool2d(kernel_size=2, stride=2),
        "conv2": nn.Conv2d(64, 128, kernel_size=3, padding=1),
        "pool2": nn.MaxPool2d(kernel_size=2, stride=2),
    }
    return [input_modules, (1, 1)]
