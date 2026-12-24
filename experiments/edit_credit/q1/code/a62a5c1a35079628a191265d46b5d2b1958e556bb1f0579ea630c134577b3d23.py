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
        # exact gelu (matches torch.nn.functional.gelu default)
        x = x * 0.5 * (1.0 + tl.erf(x * 0.7071067811865476))
        tl.store(Out + offs, x, mask=mask)


@triton.jit
def _xent_perpos_kernel(X, Target, PerPos, C, HW, B, BLOCK: tl.constexpr):
    # X layout: [B, C, HW] contiguous. Target layout: [B, HW].
    # PerPos[i] = per-position NLL = logsumexp_c(X[b,c,p]) - X[b,t,p].
    total = B * HW
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    co = tl.arange(0, BLOCK)
    cmask = co < C
    for base in range(pid, total, num):
        p = base % HW
        b = base // HW
        t = tl.load(Target + b * HW + p)
        xv = tl.load(X + b * (C * HW) + co * HW + p, mask=cmask, other=float('-inf'))
        xm = tl.max(tl.where(cmask, xv, float('-inf')), axis=0)
        esum = tl.sum(tl.exp(tl.where(cmask, xv - xm, float('-inf'))), axis=0)
        lse = xm + tl.log(esum)
        xt = tl.sum(tl.where(co == t, xv, 0.0), axis=0)
        tl.store(PerPos + base, lse - xt)


@triton.jit
def _reduce_kernel(PerPos, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for base in range(pid * BLOCK, N, num * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < N
        s = tl.sum(tl.load(PerPos + offs, mask=mask, other=0.0))
        tl.atomic_add(Out, s)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x, target):
        device = x.device
        B, C, H, W = x.shape
        HW = H * W
        n = B * C * HW
        act = torch.empty_like(x)
        _gelu_kernel[(256,)](x, act, n, BLOCK=1024)
        perpos = torch.empty(B * HW, device=device, dtype=act.dtype)
        _xent_perpos_kernel[(256,)](act, target, perpos, C, HW, B, BLOCK=32)
        out = torch.zeros(1, device=device, dtype=act.dtype)
        _reduce_kernel[(256,)](perpos, out, B * HW, BLOCK=1024)
        return out[0] / (B * HW)
