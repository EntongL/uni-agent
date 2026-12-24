import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(X, W, OUT,
                            B, C, HW,
                            T0: tl.constexpr, T1: tl.constexpr):
    pid = tl.program_id(0)
    w = tl.load(W)
    o0 = tl.arange(0, T0)
    o1 = tl.arange(0, T1)
    # iterate over all rows (b, c) in blocks of T0*T1
    for base in tl.range(0, B * C, T0 * T1):
        r0 = base + o0
        r = r0 * HW + o1[None, :]
        x = tl.load(X + r)
        p = tl.where(x > 0, x, x * w)
        ssq = tl.sum(p * p)
        inv = 1.0 / tl.sqrt(ssq)
        tl.store(OUT + r, p * inv)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        B, C, H, Wd = x.shape
        HW = H * Wd
        out = torch.empty_like(x)
        w = self.prelu.weight[0]
        T0 = 16
        T1 = 128
        _prelu_normalize_kernel[(256,)](x, w, out, B, C, HW, T0=T0, T1=T1)
        return out
