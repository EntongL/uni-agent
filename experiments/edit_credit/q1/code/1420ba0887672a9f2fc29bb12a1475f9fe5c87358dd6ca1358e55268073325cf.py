import torch
from torch import nn
import triton
import triton.language as tl


@triton.jit
def _fmod_pos(a, m):
    # Triton/C integer % truncates toward zero; convert to Python/torch floored mod
    # which is required for cyclic roll wrap of possibly-negative (coord - shift).
    return ((a % m) + m) % m


@triton.jit
def _roll12_2d_kernel(X, Y,
                      s1_eff, s2_eff,
                      Cdim, Hdim, Wdim,
                      CP: tl.constexpr, HP: tl.constexpr):
    pc = tl.program_id(0)
    ph = tl.program_id(1)
    bw = tl.program_id(2)

    b = bw // Wdim
    w = bw % Wdim

    cc = pc * CP + tl.arange(0, CP)
    hh = ph * HP + tl.arange(0, HP)

    cmask = cc < Cdim
    hmask = hh < Hdim
    mask2 = cmask[:, None] & hmask[None, :]

    # floored cyclic source coords (safe for negative coord-shift under C % semantics)
    sc = _fmod_pos(cc - s1_eff, Cdim)
    sh = _fmod_pos(hh - s2_eff, Hdim)

    HWv = Hdim * Wdim
    CHWv = Cdim * HWv

    base_x = X + b * CHWv + w
    off = sc[:, None] * HWv + sh[None, :] * Wdim
    vals = tl.load(base_x + off, mask=mask2, other=0.0)

    base_y = Y + b * CHWv + w
    yoff = cc[:, None] * HWv + hh[None, :] * Wdim
    tl.store(base_y + yoff, vals, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, input_modules, shift):
        super().__init__()
        self.module_dict = nn.ModuleDict(input_modules)
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        C = x.shape[1]
        H = x.shape[2]
        W = x.shape[3]

        N = len(self.module_dict)
        # forward applies torch.roll(x, shifts=self.shift, dims=(1,2)) once per module;
        # cyclic rolls compose additively, so N of them == one roll by N*shift on each dim.
        s1_eff = (int(self.shift[0]) * N) % C
        s2_eff = (int(self.shift[1]) * N) % H

        y = torch.empty_like(x)

        CP = 4
        HP = 32
        num_c_tiles = triton.cdiv(C, CP)
        num_h_tiles = triton.cdiv(H, HP)
        grid = (num_c_tiles, num_h_tiles, B * W)
        _roll12_2d_kernel[grid](
            x, y, s1_eff, s2_eff,
            C, H, W,
            CP=CP, HP=HP,
        )
        return y
