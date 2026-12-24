import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_kernel(Xp, Wp, Op, B, C, HW, BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    off_hw = tl.arange(0, BLOCK_HW)
    base = b * C * HW
    xptr = Xp + (base + off_hw[None, :])
    optr = Op + (base + off_hw[None, :])
    hmask = (off_hw < HW)[None, :]

    w = tl.load(Wp).to(tl.float32)

    # pass 1: accumulate sum of squares of PReLU(x) over all C and HW
    ss = tl.zeros((1, BLOCK_HW), dtype=tl.float32)
    for c in range(0, C):
        x = tl.load(xptr + c * HW, mask=hmask, other=0.0).to(tl.float32)
        pos = tl.where(x > 0, x, w * x)
        pos = tl.where(hmask, pos, 0.0)
        ss += pos * pos

    norm = tl.rsqrt(ss)

    # pass 2: recompute PReLU and store normalized
    for c in range(0, C):
        x = tl.load(xptr + c * HW, mask=hmask, other=0.0).to(tl.float32)
        pos = tl.where(x > 0, x, w * x)
        out = pos * norm
        tl.store(optr + c * HW, out.to(Op.dtype.element_ty), mask=hmask)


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

        BLOCK_HW = 128
        grid = (B,)
        _prelu_norm_kernel[grid](x, w, out, B, C, HW, BLOCK_HW=BLOCK_HW)
        return out
