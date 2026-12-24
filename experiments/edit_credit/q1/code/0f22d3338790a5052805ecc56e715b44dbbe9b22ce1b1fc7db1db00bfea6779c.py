import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_dim1_kernel(x1, x2, out,
                       B, M, SPLIT, D,
                       BR: tl.constexpr, BB: tl.constexpr):
    # out shape (M, B); out[r, b] = cat[b, r]; cat[b, r] = x1[b, r] if r<SPLIT else x2[b, r-SPLIT]
    # x1 shape (B, SPLIT) row-stride SPLIT ; x2 shape (B, D) row-stride D
    pr = tl.program_id(0)
    pb = tl.program_id(1)
    r = pr * BR + tl.arange(0, BR)
    b = pb * BB + tl.arange(0, BB)

    r2d = r[:, None]
    b2d = b[None, :]

    # p1[rr, bb] = x1[bb, r]  addr = bb * SPLIT + r
    p1 = x1 + b2d * SPLIT + r2d
    # p2[rr, bb] = x2[bb, r - SPLIT]  addr = bb * D + (r - SPLIT)
    p2 = x2 + b2d * D + (r2d - SPLIT)

    in1 = (r2d < SPLIT) & (r2d < M) & (b2d < B)
    in2 = (r2d >= SPLIT) & (r2d < M) & (b2d < B)

    v1 = tl.load(p1, mask=in1, other=0.0)
    v2 = tl.load(p2, mask=in2, other=0.0)
    val = v1 + v2

    po = out + r2d * B + b2d
    tl.store(po, val, mask=(r2d < M) & (b2d < B))


@triton.jit
def _cat_t_dim0_kernel(x1, x2, out,
                       Bt, M, SPLIT,
                       MB: tl.constexpr, NB: tl.constexpr):
    # x1 (B1,M) x2 (B2,M) cat dim0 -> (Bt, M) -> t -> (M, Bt)
    # out[m, b] = cat[b, m] = x1[b, m] if b<SPLIT else x2[b-SPLIT, m]
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    m = pm * MB + tl.arange(0, MB)
    b = pn * NB + tl.arange(0, NB)

    mrow = m[:, None]
    rb = b[None, :]
    in1 = (rb < SPLIT) & (rb < Bt) & (mrow < M)
    in2 = (rb >= SPLIT) & (rb < Bt) & (mrow < M)

    src1 = tl.where(rb < SPLIT, b, 0)
    src2 = tl.where(rb >= SPLIT, b - SPLIT, 0)
    p1 = x1 + tl.broadcast_to(src1, (MB, NB)) * M + mrow
    p2 = x2 + tl.broadcast_to(src2, (MB, NB)) * M + mrow
    v1 = tl.load(p1, mask=in1, other=0.0)
    v2 = tl.load(p2, mask=in2, other=0.0)
    val = v1 + v2
    po = out + mrow * Bt + rb
    tl.store(po, val, mask=(mrow < M) & (rb < Bt))


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        if self.cat_dim == 0:
            B1 = x1.shape[0]
            B2 = x2.shape[0]
            M1 = x1.shape[1]
            Bt = B1 + B2
            SPLIT = B1
            out = torch.empty((M1, Bt), device=x1.device, dtype=x1.dtype)
            MB = 16
            NB = 16
            grid_m = triton.cdiv(M1, MB)
            grid_n = triton.cdiv(Bt, NB)
            _cat_t_dim0_kernel[(grid_m, grid_n)](x1, x2, out, Bt, M1, SPLIT, MB=MB, NB=NB)
            return out

        B = x1.shape[0]
        SPLIT = x1.shape[1]
        D = x2.shape[1]
        M = SPLIT + D
        out = torch.empty((M, B), device=x1.device, dtype=x1.dtype)
        BR = 32
        BB = 8
        grid_r = triton.cdiv(M, BR)
        grid_b = triton.cdiv(B, BB)
        _cat_t_dim1_kernel[(grid_r, grid_b)](x1, x2, out, B, M, SPLIT, D, BR=BR, BB=BB)
        return out
