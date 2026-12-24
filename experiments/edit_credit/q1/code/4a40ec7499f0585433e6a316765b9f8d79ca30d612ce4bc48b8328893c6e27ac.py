import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- cat_dim == 1 : out[r,b] = x1[b,r] if r<D1 else x2[b,r-D1] ----
@triton.jit
def _cat1_t_p1(P1, O, D1, B,
               TQ: tl.constexpr, TB: tl.constexpr):
    q = tl.program_id(0)
    bq = tl.program_id(1)
    rr = q * TQ + tl.arange(0, TQ)
    bb = bq * TB + tl.arange(0, TB)
    mask = (rr < D1)[:, None] & (bb < B)[None, :]
    vals = tl.load(P1 + bb[None, :] * D1 + rr[:, None], mask=mask, other=0.0)
    tl.store(O + rr[:, None] * B + bb[None, :], vals, mask=mask)


@triton.jit
def _cat1_t_p2(P2, O, D1, D2, B,
               TQ: tl.constexpr, TB: tl.constexpr):
    q = tl.program_id(0)
    bq = tl.program_id(1)
    rr = q * TQ + tl.arange(0, TQ)
    bb = bq * TB + tl.arange(0, TB)
    mask = (rr < D2)[:, None] & (bb < B)[None, :]
    vals = tl.load(P2 + bb[None, :] * D2 + rr[:, None], mask=mask, other=0.0)
    tl.store(O + (D1 + rr[:, None]) * B + bb[None, :], vals, mask=mask)


# ---- cat_dim == 0 : out[r,b] = x1[r,b] if r<D1 else x2[r-D1,b] ----
@triton.jit
def _cat0_t_p1(P1, O, B,
               TQ: tl.constexpr, TB: tl.constexpr):
    q = tl.program_id(0)
    bq = tl.program_id(1)
    rr = q * TQ + tl.arange(0, TQ)
    bb = bq * TB + tl.arange(0, TB)
    mask = (rr < B)[:, None] & (bb < B)[None, :]
    vals = tl.load(P1 + rr[:, None] * B + bb[None, :], mask=mask, other=0.0)
    tl.store(O + rr[:, None] * B + bb[None, :], vals, mask=mask)


@triton.jit
def _cat0_t_p2(P2, O, B,
               TQ: tl.constexpr, TB: tl.constexpr):
    q = tl.program_id(0)
    bq = tl.program_id(1)
    rr = q * TQ + tl.arange(0, TQ)
    bb = bq * TB + tl.arange(0, TB)
    mask = (rr < B)[:, None] & (bb < B)[None, :]
    vals = tl.load(P2 + rr[:, None] * B + bb[None, :], mask=mask, other=0.0)
    tl.store(O + (B + rr[:, None]) * B + bb[None, :], vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        dev = x1.device
        D1 = self.dim1
        D2 = self.dim2
        cd = self.cat_dim
        x1c = x1.contiguous()
        x2c = x2.contiguous()
        TQ = 8
        TB = 32

        if cd == 1:
            B = x1.shape[0]
            R = D1 + D2
            out = torch.empty((R, B), device=dev, dtype=x1.dtype)
            _cat1_t_p1[(triton.cdiv(D1, TQ), triton.cdiv(B, TB))](
                x1c, out, D1, B, TQ=TQ, TB=TB)
            _cat1_t_p2[(triton.cdiv(D2, TQ), triton.cdiv(B, TB))](
                x2c, out, D1, D2, B, TQ=TQ, TB=TB)
            return out
        else:
            B = x1.shape[1]
            R = D1 + D2
            out = torch.empty((R, B), device=dev, dtype=x1.dtype)
            _cat0_t_p1[(triton.cdiv(B, TQ), triton.cdiv(B, TB))](
                x1c, out, B, TQ=TQ, TB=TB)
            _cat0_t_p2[(triton.cdiv(B, TQ), triton.cdiv(B, TB))](
                x2c, out, B, TQ=TQ, TB=TB)
            return out
