import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(X, Z1, Z2, Z3, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n
    x = tl.load(X + offs, mask=m)
    sp = tl.log(1.0 + tl.exp(x))
    t = tl.exp(sp)
    tanh_sp = (t - 1.0) / (t + 1.0)
    mish = x * tanh_sp
    # primary: 0.2 * (mish/2) + 0.5  (literal /2.0 then literal 0.2x+0.5)
    z1 = 0.2 * (mish * 0.5) + 0.5
    # diag2: 0.1 * mish + 0.5  (folded, A1 math)
    z2 = 0.1 * mish + 0.5
    # diag3: mish + 0.5  (G1, expected to fail)
    z3 = mish + 0.5
    tl.store(Z1 + offs, z1, mask=m)
    tl.store(Z2 + offs, z2, mask=m)
    tl.store(Z3 + offs, z3, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        z1 = torch.empty_like(x)
        z2 = torch.empty_like(x)
        z3 = torch.empty_like(x)
        BLOCK_SIZE = 1024
        _diag_kernel[(triton.cdiv(n, BLOCK_SIZE),)](x, z1, z2, z3, n, BLOCK_SIZE=BLOCK_SIZE)
        return z1
