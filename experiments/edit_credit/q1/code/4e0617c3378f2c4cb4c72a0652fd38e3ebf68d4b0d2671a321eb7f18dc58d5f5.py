import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(X, OUT,
                        H, W, SHIFT,
                        C: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
                        BLOCK_L: tl.constexpr):
    pid = tl.program_id(0)
    l0 = pid * BLOCK_L
    L = H * W
    l = l0 + tl.arange(0, BLOCK_L)          # [BL]
    mask_l = l < L

    row = l // W
    col = l % W
    sr = (row - SHIFT) % H
    sc = (col - SHIFT) % W

    n = tl.arange(0, C)                      # [C]
    kc = tl.arange(0, KH)
    kr = tl.arange(0, KW)

    # 2D tiles: channel axis [C] x position axis [BL]
    n2 = n[:, None]                          # [C,1]
    m2 = mask_l[None, :]                     # [1,BL]
    sr2 = sr[None, :]                        # [1,BL]
    sc2 = sc[None, :]
    l2 = l[None, :]                          # [1,BL]

    for ci in tl.range(0, C):
        for ki in tl.range(0, KH):
            for kj in tl.range(0, KW):
                rr = (sr2 + ki) % H          # [1,BL]
                cc = (sc2 + kj) % W
                src = ((n2 * H + rr) * W + cc) * C + ci   # [C,BL]
                val = tl.load(X + src, mask=m2, other=0.0)
                out = (ci * KH * KW + ki * KW + kj) * L + l2
                tl.store(OUT + out, val, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.height = height
        self.width = width

    def forward(self, x):
        N, C, H, W = x.shape
        KH, KW = self.kernel_size
        shift = self.shift_amount
        L = H * W
        M = C * KH * KW

        out = torch.empty((N, M, L), dtype=x.dtype, device=x.device)

        BLOCK_L = 64
        grid = (triton.cdiv(L, BLOCK_L),)
        _roll_unfold_kernel[grid](x, out, H, W, shift,
                                  C=C, KH=KH, KW=KW, BLOCK_L=BLOCK_L)
        return out
