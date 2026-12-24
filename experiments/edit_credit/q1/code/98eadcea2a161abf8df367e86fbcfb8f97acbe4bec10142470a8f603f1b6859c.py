import torch
from torch import nn
import triton
import triton.language as tl


@triton.jit
def _roll12_kernel(Xp, Op,
                   C, H, W,
                   ns1, ns2,
                   sB, sC, sH,
                   HW, CHW,
                   total,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # decompose linear idx (over full B*C*H*W) into (n, i, j, k)
    n = offs // CHW
    rem1 = offs - n * CHW
    i = rem1 // HW
    rem2 = rem1 - i * HW
    j = rem2 // W
    k = rem2 - j * W

    # source indices after net cyclic roll on dims (1,2)
    # si = i - ns1 lies in (-(C-1), C-1); one conditional +C folds it to [0, C)
    si = i - ns1
    si = tl.where(si < 0, si + C, si)
    sj = j - ns2
    sj = tl.where(sj < 0, sj + H, sj)

    src = (n * sB + si * sC + sj * sH) + k
    val = tl.load(Xp + src, mask=mask)
    tl.store(Op + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_modules, shift):
        super().__init__()
        self.module_dict = nn.ModuleDict(input_modules)
        self.shift = shift
        # The reference loop body only counts dict iterations; each iteration is a
        # torch.roll(shifts=shift, dims=(1,2)). Net cyclic roll == one roll by
        # (N*shift) reduced mod the rolled-dim extents.
        self._nmods = len(input_modules)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = int(x.shape[0]), int(x.shape[1]), int(x.shape[2]), int(x.shape[3])

        N = self._nmods
        ns1 = (N * int(self.shift[0])) % C
        ns2 = (N * int(self.shift[1])) % H

        out = torch.empty_like(x)

        sW = 1
        sH = W
        sC = H * W
        sB = C * H * W
        HW = H * W
        CHW = C * H * W
        total = B * C * H * W

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll12_kernel[grid](
            x, out,
            C, H, W,
            ns1, ns2,
            sB, sC, sH,
            HW, CHW,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
