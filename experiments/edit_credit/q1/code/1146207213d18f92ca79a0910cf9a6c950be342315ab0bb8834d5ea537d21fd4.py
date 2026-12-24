import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats(X, S1, S2, HW, CH, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * HW
    acc1 = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    acc2 = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, CH, BLOCK_SIZE):
        cur = start + offs
        m = cur < HW
        x = tl.load(X + base + cur, mask=m, other=0.0)
        acc1 += x
        acc2 += x * x
    s1 = tl.sum(acc1)
    s2 = tl.sum(acc2)
    tl.store(S1 + pid, s1)
    tl.store(S2 + pid, s2)


@triton.jit
def _gn_apply(X, W, B, Y, S1, S2, HW, CH, eps, AFFINE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * HW
    s1 = tl.load(S1 + pid)
    s2 = tl.load(S2 + pid)
    mean = s1 / HW
    var = s2 / HW - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    if AFFINE:
        w = tl.load(W + pid)
        b = tl.load(B + pid)
    else:
        w = 1.0
        b = 0.0
    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, CH, BLOCK_SIZE):
        cur = start + offs
        m = cur < HW
        x = tl.load(X + base + cur, mask=m, other=0.0)
        y = (x - mean) * rstd * w + b
        tl.store(Y + base + cur, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        dev = x.device
        x = x.contiguous()
        y = torch.empty_like(x)
        total = N * C
        s1 = torch.empty((total,), dtype=torch.float32, device=dev)
        s2 = torch.empty((total,), dtype=torch.float32, device=dev)
        CH = HW
        BLOCK_SIZE = 32768 if HW > 32768 else triton.next_power_of_2(HW)
        _gn_stats[(total,)](x, s1, s2, HW, CH, BLOCK_SIZE=BLOCK_SIZE)
        _gn_apply[(total,)](x, self.weight, self.bias, y, s1, s2, HW, CH, self.eps, self.affine, BLOCK_SIZE=BLOCK_SIZE)
        return y
