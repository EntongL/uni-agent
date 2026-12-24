import torch
import torch.nn as nn
import triton
import triton.language as tl


# Pass 1: P[c, BHW+bh] = prelu(x[b,c,*]).  x is contiguous [B,C,HW]; its flat
# offset of (b,c) is (b*C+c)*HW.  A flat position j of x maps to
# b=j//(C*HW), c=(j//(HW))%C, hw=j%HW, and to P[c, BHW+b*HW+hw].
@triton.jit
def _prelu_kernel(X, W, P, C, HW, BHW, BLOCK_SIZE: tl.constexpr):
    base = tl.arange(0, BLOCK_SIZE)
    b = base // (C * HW)
    c = (base // HW) % C
    hw = base % HW
    x = tl.load(X + base)
    w = tl.load(W + c)
    p = tl.where(x > 0, x, x * w)
    tl.store(P + c * BHW + b * HW + hw, p)


# Pass 2: for each (c, bh) accumulate sum of squares over all C channels, then
# write Y[c, BHW+bh] = P[c, BHW+bh] / sqrt(sum_c P[c,BHW+bh]^2).  This is the
# proven-contiguous offset form (base + (base//BHW)*C*BHW + c*BHW + hw).
@triton.jit
def _norm_kernel(P, Y, C, HW, BHW, BLOCK_SIZE: tl.constexpr):
    c = tl.program_id(0)
    pid_t = tl.program_id(1)
    offs = pid_t * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < BHW
    s = tl.zeros((BLOCK_SIZE,), dtype=P.dtype.element_ty)
    for cc in tl.range(0, C):
        val = tl.load(P + cc * BHW + offs, mask=mask, other=0.0)
        s += val * val
    inv = 1.0 / tl.sqrt(s + 1e-12)
    p = tl.load(P + c * BHW + offs, mask=mask, other=0.0)
    tl.store(Y + c * BHW + offs, p * inv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        BHW = B * HW
        BLOCK_SIZE = 1024
        numel = B * C * HW
        num_tiles = triton.cdiv(BHW, BLOCK_SIZE)

        P = torch.empty_like(x)
        Y = torch.empty_like(x)

        _prelu_kernel[(triton.cdiv(numel, BLOCK_SIZE),)](
            x, self.prelu.weight, P, C, HW, BHW, BLOCK_SIZE=BLOCK_SIZE
        )
        _norm_kernel[(C, num_tiles)](
            P, Y, C, HW, BHW, BLOCK_SIZE=BLOCK_SIZE
        )
        return Y
