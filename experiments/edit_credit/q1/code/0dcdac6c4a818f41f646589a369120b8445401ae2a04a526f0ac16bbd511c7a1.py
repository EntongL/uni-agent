import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pass1_kernel(X, M, SUM, N, HW, NT, BT: tl.constexpr):
    pid = tl.program_id(0)
    t = tl.program_id(1)
    offs = t * BT + tl.arange(0, BT)
    mrow = offs < HW
    base = pid * N * HW
    x = tl.load(X + base + offs, mask=mrow, other=float("-inf"))
    e2x = tl.exp(2.0 * x)
    tval = (e2x - 1.0) / (e2x + 1.0)
    mrow = mrow & (x != float("-inf"))
    tval = tl.where(mrow, tval, float("-inf"))
    local_m = tl.max(tval, 0)
    tl.atomic_max(M + pid, local_m)
    e = tl.exp(tval - local_m)
    e = tl.where(mrow, e, 0.0)
    tl.atomic_add(SUM + pid, tl.sum(e, 0))


@triton.jit
def _pass2_kernel(X, M, SUM, Y, N, HW, NT, BT: tl.constexpr):
    pid = tl.program_id(0)
    t = tl.program_id(1)
    offs = t * BT + tl.arange(0, BT)
    mrow = offs < HW
    base = pid * N * HW
    x = tl.load(X + base + offs, mask=mrow, other=float("-inf"))
    e2x = tl.exp(2.0 * x)
    tval = (e2x - 1.0) / (e2x + 1.0)
    mrow = mrow & (x != float("-inf"))
    m = tl.load(M + pid)
    s = tl.load(SUM + pid)
    e = tl.exp(tval - m)
    e = tl.where(mrow, e / s, 0.0)
    tl.store(Y + base + offs, e, mask=mrow)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        x = x.contiguous()
        B, N = x.shape[0], x.shape[1]
        HW = x.numel() // (B * N)
        out = torch.empty_like(x)
        x2 = x.view(B, N, HW)
        out2 = out.view(B, N, HW)
        BN = B * N
        BT = 1024
        NT = (HW + BT - 1) // BT
        mbuf = torch.full((BN,), float("-inf"), device=x.device, dtype=x.dtype)
        sbuf = torch.zeros((BN,), device=x.device, dtype=x.dtype)
        _pass1_kernel[(BN, NT)](x2, mbuf, sbuf, N, HW, NT, BT=BT)
        _pass2_kernel[(BN, NT)](x2, mbuf, sbuf, out2, N, HW, NT, BT=BT)
        return out.view(orig_shape)
