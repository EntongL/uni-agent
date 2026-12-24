import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(X, W, P, C, HW, BHW, BLOCK_SIZE: tl.constexpr):
    # grid: (BHW/BLOCK, C).  flat linear offset: (b*C + c)*HW + hw
    pid_t = tl.program_id(0)
    c = tl.program_id(1)
    offs = pid_t * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < BHW
    x = tl.load(X + c * BHW + offs, mask=mask, other=0.0)
    w = tl.load(W + c)
    p = tl.where(x > 0, x, x * w)
    tl.store(P + c * BHW + offs, p, mask=mask)


@triton.jit
def _norm_kernel(P, Y, C, HW, BHW, BLOCK_SIZE: tl.constexpr):
    # grid: (BHW/BLOCK,).  Each program owns one HW-slice and loops over all C.
    pid_t = tl.program_id(0)
    offs = pid_t * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < BHW
    s = tl.zeros((BLOCK_SIZE,), dtype=P.dtype.element_ty)
    for c in tl.range(0, C):
        s += tl.load(P + c * BHW + offs, mask=mask, other=0.0) ** 2
    inv = 1.0 / tl.sqrt(s + 1e-12)
    for c in tl.range(0, C):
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
        BLOCK_SIZE = 256
        num_tiles = triton.cdiv(BHW, BLOCK_SIZE)

        P = torch.empty_like(x)
        Y = torch.empty_like(x)

        _prelu_kernel[(num_tiles, C)](
            x, self.prelu.weight, P, C, HW, BHW, BLOCK_SIZE=BLOCK_SIZE
        )
        _norm_kernel[(num_tiles,)](
            P, Y, C, HW, BHW, BLOCK_SIZE=BLOCK_SIZE
        )
        return Y
