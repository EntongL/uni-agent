import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(
    X, MEAN, RSTD,
    NCHW, EPS,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    base = c * NCHW
    offs = tl.arange(0, BLOCK)
    s1 = tl.zeros([BLOCK], tl.float32)
    s2 = tl.zeros([BLOCK], tl.float32)
    for start in range(0, NCHW, BLOCK):
        idx = start + offs
        mask = idx < NCHW
        x = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
        s1 += x
        s2 += x * x
    m1 = tl.sum(s1, axis=0)
    m2 = tl.sum(s2, axis=0)
    mean = m1 / NCHW
    var = (m2 / NCHW) - (mean * mean)
    if NCHW > 1:
        var = var * (NCHW / (NCHW - 1))
    rstd = 1.0 / tl.sqrt(var + EPS)
    tl.store(MEAN + c, mean)
    tl.store(RSTD + c, rstd)
    print("DIAG_P")
    print(c)
    print("DIAG_B")
    print(base)
    print("DIAG_M")
    print(mean)
    print("DIAG_R")
    print(rstd)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.num_features = num_features
        self.num_groups = num_groups
        self.batchnorm = nn.BatchNorm2d(num_features)
        self.eps = self.batchnorm.eps

    def forward(self, x):
        B, C, H, Wd = x.shape
        HW = H * Wd
        G = self.num_groups
        eps = float(self.eps)
        NCHW = B * HW
        mean = torch.empty(C, dtype=torch.float32, device=x.device)
        rstd = torch.empty(C, dtype=torch.float32, device=x.device)
        _diag_kernel[(C,)](x, mean, rstd, NCHW, eps, BLOCK=256)
        return x
