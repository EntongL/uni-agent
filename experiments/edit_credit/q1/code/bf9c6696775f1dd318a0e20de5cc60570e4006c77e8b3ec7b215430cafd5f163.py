import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_kernel(Xp, Wp, Op, B, C, HW, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    off_c = tl.arange(0, BLOCK_C)
    cmask = off_c < C

    base = b * C * HW
    w = tl.load(Wp + off_c, mask=cmask, other=0.0).to(tl.float32)
    w2 = w[:, None]

    # pass 1: accumulate sum of squares over C and HW
    ss = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for hw0 in range(0, HW, BLOCK_HW):
        off_hw = hw0 + tl.arange(0, BLOCK_HW)
        hmask2 = (off_hw < HW)[None, :]
        mask = cmask[:, None] & hmask2
        ptr = Xp + (base + off_c[:, None] * HW + off_hw[None, :])
        x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        pos = tl.where(x > 0, x, w2 * x)
        ss += tl.sum(pos * pos, axis=0)

    norm = tl.rsqrt(ss)

    # pass 2: recompute PReLU and store normalized
    for hw0 in range(0, HW, BLOCK_HW):
        off_hw = hw0 + tl.arange(0, BLOCK_HW)
        hmask2 = (off_hw < HW)[None, :]
        mask = cmask[:, None] & hmask2
        ptr = Xp + (base + off_c[:, None] * HW + off_hw[None, :])
        x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        pos = tl.where(x > 0, x, w2 * x)
        norm2 = norm[None, :]
        out = pos * norm2
        tl.store(Op + (base + off_c[:, None] * HW + off_hw[None, :]), out.to(Op.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        x = x.contiguous()
        out = torch.empty_like(x)
        w = self.prelu.weight

        BLOCK_C = max(16, triton.next_power_of_2(C))
        BLOCK_HW = 64
        grid = (B,)
        _prelu_norm_kernel[grid](x, w, out, B, C, HW, BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
