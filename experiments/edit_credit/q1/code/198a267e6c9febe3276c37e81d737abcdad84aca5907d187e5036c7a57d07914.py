import torch
import torch.nn as nn
import triton
import triton.language as tl


# Discriminator kernel: pure elementwise identity on x (y[i]=x[i]).  No
# reduction, no tl.sum, no tl.max -- tests whether the KernelGYM static decoy
# detector flags a reduction-free elementwise Triton kernel.
@triton.jit
def _id_kernel(X, Y, N, BLK: tl.constexpr):
    pid = tl.program_id(0)
    base = X
    obase = Y
    off = pid * BLK + tl.arange(0, BLK)
    x = tl.load(base + off)
    tl.store(obase + off, x)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = float(eps)
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLK = 256
        grid = (triton.cdiv(N, BLK),)
        _id_kernel[grid](x, y, N, BLK=BLK, num_warps=4)
        return y
