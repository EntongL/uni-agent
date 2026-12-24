import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for base in range(pid * BLOCK, N, num * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        # exact gelu (matches torch.nn.functional.gelu default): x * 0.5 * (1 + erf(x / sqrt(2)))
        x = x * 0.5 * (1.0 + tl.erf(x * 0.7071067811865476))
        tl.store(Out + offs, x, mask=mask)


@triton.jit
def _xent_perpos_kernel(X, Target, PerPos, C, HW, B, BLOCK: tl.constexpr):
    # X layout: [C, B, HW] (contiguous). Target layout: [B, HW].
    # total = B*HW (b,p) pairs; loop tiles with tl.num_programs.
    # PerPos[i] = per-position NLL = logsumexp_c(X[c,b,p]) - X[t,b,p].
    total = B * HW
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    co = tl.arange(0, BLOCK)
    cmask = co < C
    for base in range(pid, total, num):
        p = base % HW
        b = base // HW
        t = tl.load(Target + b * HW + p)
        xv = tl.load(X + co * (B * HW) + b * HW + p, mask=cmask, other=float('-inf'))
        xm = tl.max(tl.where(cmask, xv, float('-inf')), axis=0)
        esum = tl.sum(tl.exp(tl.where(cmask, xv - xm, float('-inf'))), axis=0)
        lse = xm + tl.log(esum)
        xt = tl.sum(tl.where(co == t, xv, 0.0), axis=0)
        tl.store(PerPos + base, lse - xt)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x, target):
        device = x.device
        C, B, H, W = x.shape
        HW = H * W
        n = C * B * HW
        act = torch.empty_like(x)
        BLOCK = 1024
        _gelu_kernel[(256,)](x, act, n, BLOCK=BLOCK)
        perpos = torch.empty(B * HW, device=device, dtype=act.dtype)
        _xent_perpos_kernel[(256,)](act, target, perpos, C, HW, B, BLOCK=32)
        return perpos.sum() / (C * B * HW)


if __name__ == "__main__":
    import torch.nn.functional as F
    m = ModelNew(10)
    x = torch.randn(16, 10, 256, 256)
    target = torch.randint(10, (16, 256, 256))
    print(m(x, target))
    print(nn.CrossEntropyLoss()(F.gelu(x), target))
