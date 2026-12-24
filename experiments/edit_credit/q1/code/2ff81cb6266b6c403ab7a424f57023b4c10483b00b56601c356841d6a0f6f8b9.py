import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_kernel(Xp, Wp, Op, B, C, HW, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    off_c = tl.arange(0, BLOCK_C)
    off_hw = tl.arange(0, BLOCK_HW)

    base = b * C * HW
    # mask channels (C < BLOCK_C possible)
    cmask = off_c < C
    cmask2 = cmask[:, None]
    hmask2 = (off_hw < HW)[None, :]
    mask = cmask2 & hmask2

    ptr = Xp + (base + off_c[:, None] * HW + off_hw[None, :])
    x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)

    # per-channel PReLU weight (broadcast over HW)
    w = tl.load(Wp + off_c, mask=cmask, other=0.0).to(tl.float32)
    w2 = w[:, None]
    pos = tl.where(x > 0, x, w2 * x)

    # L2 normalize over dim=1 (C)
    sq = tl.sum(pos * pos, axis=1)  # (BLOCK_HW,)
    norm = tl.rsqrt(sq)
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
