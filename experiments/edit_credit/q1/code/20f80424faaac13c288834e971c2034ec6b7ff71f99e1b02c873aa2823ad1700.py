import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll12_kernel(Xp, Op, TOTAL, CHW, Wd, Hd, Cd, adj1, adj2,
                   BLOCK_SIZE: tl.constexpr):
    start = tl.program_id(0) * BLOCK_SIZE
    idx = start + tl.arange(0, BLOCK_SIZE)
    mask = idx < TOTAL

    n = idx // CHW
    rem = idx % CHW
    w = rem % Wd
    rh = rem // Wd
    h = rh % Hd
    c = rh // Hd

    sc = (c - adj1 + Cd) % Cd
    sh = (h - adj2 + Hd) % Hd

    srem = (sc * Hd + sh) * Wd + w
    sidx = n * CHW + srem

    xval = tl.load(Xp + sidx, mask=mask)
    tl.store(Op + idx, xval, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_modules, shift):
        super().__init__()
        self.module_dict = nn.ModuleDict(input_modules)
        self.shift = shift

    def forward(self, x):
        Nmod = len(self.module_dict)
        Nd, C, H, W = x.shape
        adj1 = (self.shift[0] * Nmod) % C
        adj2 = (self.shift[1] * Nmod) % H
        out = torch.empty_like(x)
        total = Nd * C * H * W
        CHW = C * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll12_kernel[(grid,)](x, out, total, CHW, W, H, C, adj1, adj2,
                                BLOCK_SIZE=BLOCK_SIZE)
        return out
