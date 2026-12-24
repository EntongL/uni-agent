import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tn_reduce_kernel(
    x_ptr, red_ptr,
    B, S, D, P,
    NUM_PROG,
    IS_P1: tl.constexpr,
    IS_P2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # red[s*D + d] = sum_b |x[b,s,d]|^P, accumulated in float64 (exact).
    # Per-element column mask keeps the gather correct even when S*D < BLOCK.
    pid = tl.program_id(0)
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    total = B * S * D
    valid = offs < total

    d = offs % D
    tmp = offs // D
    b = tmp % B
    s = tmp // B
    rd = s * D + d
    src = b * (S * D) + s * D + d

    x = tl.load(x_ptr + src, mask=valid, other=0.0)
    xf = x.to(tl.float64)
    if IS_P1:
        term = tl.abs(xf)
    elif IS_P2:
        term = xf * xf
    else:
        a = tl.abs(xf)
        a = tl.where(a == 0.0, 1.0, a)
        term = tl.exp(P * tl.log(a))

    c = tl.arange(0, BLOCK)
    t = tl.zeros((BLOCK, BLOCK), dtype=tl.float64)
    m = (rd[None, :] == c[:, None]) & valid[None, :]
    t = t + tl.where(m, term[None, :], 0.0)
    acc = tl.sum(t, axis=1)
    tl.store(red_ptr + c, acc, mask=(c < S * D))


@triton.jit
def _tn_write_kernel(
    x_ptr, red_ptr, out_ptr,
    B, S, D, P,
    NUM_PROG,
    IS_P1: tl.constexpr,
    IS_P2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # out[s,b,d] = x[b,s,d] / norm(s,d); norm = (red[s*D+d])^(1/P), float64.
    pid = tl.program_id(0)
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    total = B * S * D
    valid = offs < total

    d = offs % D
    tmp = offs // D
    b = tmp % B
    s = tmp // B
    rd = s * D + d
    src = b * (S * D) + s * D + d

    x = tl.load(x_ptr + src, mask=valid, other=0.0)
    xf = x.to(tl.float64)

    c = tl.arange(0, BLOCK)
    rdv = tl.zeros((BLOCK, BLOCK), dtype=tl.float64)
    m = (rd[None, :] == c[:, None]) & valid[None, :]
    rload = tl.load(red_ptr + c[:, None], mask=(c[:, None] < S * D), other=0.0)
    rdv = rdv + tl.where(m, rload, 0.0)
    ss = tl.sum(rdv, axis=1)  # float64

    if IS_P1:
        norm = ss
    elif IS_P2:
        norm = tl.sqrt(ss)
    else:
        norm = tl.exp(tl.log(ss) / P)
    norm = tl.where(norm == 0.0, 1.0, norm)

    ov = xf / norm
    tl.store(out_ptr + offs, ov.to(x.dtype), mask=valid)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        p = self.p
        pf = float(p)
        x = x.contiguous()
        B, S, D = x.shape
        out = torch.empty((S, B, D), device=x.device, dtype=x.dtype)
        red = torch.empty((S * D,), device=x.device, dtype=torch.float64)

        IS_P1 = (pf == 1.0)
        IS_P2 = (pf == 2.0)
        BLOCK = 32
        NUM_PROG = 256

        _tn_reduce_kernel[(NUM_PROG,)](
            x, red, B, S, D, pf, NUM_PROG,
            IS_P1=IS_P1, IS_P2=IS_P2, BLOCK=BLOCK,
        )
        _tn_write_kernel[(NUM_PROG,)](
            x, red, out, B, S, D, pf, NUM_PROG,
            IS_P1=IS_P1, IS_P2=IS_P2, BLOCK=BLOCK,
        )
        return out
