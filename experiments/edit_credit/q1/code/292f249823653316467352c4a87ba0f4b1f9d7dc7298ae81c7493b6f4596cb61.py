import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_kernel(Xp, Wp, Op, B, C, HW, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    # One program handles one batch row of the contiguous (B,C,H,W) buffer.
    # Loads x[b, c, hw] at base + c*HW + hw (C-major contiguous); PReLU with the
    # scalar weight in fp32; L2-normalizes over dim=1 (C):
    #   norm(b,c,hw) = 1 / sqrt( sum_{c'} PReLU(x[b,c',hw])^2 ).
    b = tl.program_id(0)
    off_c = tl.arange(0, BLOCK_C)
    off_hw = tl.arange(0, BLOCK_HW)
    cmask = off_c < C
    base = b * C * HW

    w = tl.load(Wp).to(tl.float32)

    # pass 1: sum of squares over C for each (b, hw)
    ss = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for hw0 in range(0, HW, BLOCK_HW):
        off_hw2 = hw0 + off_hw
        hmask = (off_hw2 < HW)[None, :]
        mask = cmask[:, None] & hmask
        ptr = Xp + (base + off_c[:, None] * HW + off_hw2[None, :])
        x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        pos = tl.where(x > 0, x, w * x)
        pos = tl.where(mask, pos, 0.0)
        ss += tl.sum(pos * pos, axis=0)

    norm = tl.rsqrt(ss)[None, :]

    # pass 2: store PReLU(x)/norm to the same contiguous (B,C,H,W) layout
    for hw0 in range(0, HW, BLOCK_HW):
        off_hw2 = hw0 + off_hw
        hmask = (off_hw2 < HW)[None, :]
        mask = cmask[:, None] & hmask
        ptr = Xp + (base + off_c[:, None] * HW + off_hw2[None, :])
        x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        pos = tl.where(x > 0, x, w * x)
        out = pos * norm
        tl.store(Op + (base + off_c[:, None] * HW + off_hw2[None, :]),
                 out.to(Op.dtype.element_ty), mask=mask)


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
