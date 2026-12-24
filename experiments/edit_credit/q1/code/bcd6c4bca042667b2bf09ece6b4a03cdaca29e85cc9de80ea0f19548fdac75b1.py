import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_kernel(Xp, Wp, Op, B, C, HW, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    off_c = tl.arange(0, BLOCK_C)
    off_hw = tl.arange(0, BLOCK_HW)
    cmask = off_c < C
    hmask = off_hw < HW
    mask = cmask[:, None] & hmask[None, :]

    base = b * C * HW
    w = tl.load(Wp).to(tl.float32)

    # pass 1: sum of squares of PReLU(x) over all C and HW
    ss = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for hw0 in range(0, HW, BLOCK_HW):
        off_hw2 = hw0 + off_hw
        m2 = cmask[:, None] & (off_hw2 < HW)[None, :]
        ptr = Xp + (base + off_c[:, None] * HW + off_hw2[None, :])
        x = tl.load(ptr, mask=m2, other=0.0).to(tl.float32)
        pos = tl.where(x > 0, x, w * x)
        ss += tl.sum(pos * pos, axis=0)

    norm = tl.rsqrt(ss)[None, :]

    # pass 2: recompute PReLU and store normalized
    for hw0 in range(0, HW, BLOCK_HW):
        off_hw2 = hw0 + off_hw
        m2 = cmask[:, None] & (off_hw2 < HW)[None, :]
        ptr = Xp + (base + off_c[:, None] * HW + off_hw2[None, :])
        x = tl.load(ptr, mask=m2, other=0.0).to(tl.float32)
        pos = tl.where(x > 0, x, w * x)
        out = pos * norm
        tl.store(Op + (base + off_c[:, None] * HW + off_hw2[None, :]), out.to(Op.dtype.element_ty), mask=m2)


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
