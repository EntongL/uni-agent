import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_dim1_kernel(x1, x2, out,
                       B, M, SPLIT,
                       BS: tl.constexpr, BD: tl.constexpr):
    # out shape (M, B); out[r, b] = cat[r, b]; cat[r, b] = x1[b, r] if r<SPLIT else x2[b, r-SPLIT]
    # We tile over r (rows of out) and b (cols of out).
    # Use 2D block: rr = rows (BS), bb = cols (BD).
    rr = tl.arange(0, BS)
    bb = tl.arange(0, BD)
    rr2d = rr[:, None]
    bb2d = bb[None, :]

    is1 = rr < SPLIT
    src1 = rr - SPLIT          # col index into x1 when r>=SPLIT  (actually r<SPLIT uses x1)
    # NOTE: cat[r] = x1[r] for r in [0,SPLIT); cat[r] = x2[r-SPLIT] for r in [SPLIT, M)
    # so is1 (r<SPLIT) reads x1 at col r ; else reads x2 at col r-SPLIT
    col1 = rr                  # x1[b, r]
    col2 = rr - SPLIT          # x2[b, r-SPLIT]

    # p1[rr, bb] = x1[bb, col1[rr]]  -> addr = bb * M + col1[rr]
    p1 = x1 + bb2d * M + rr2d
    p2 = x2 + bb2d * M + (rr2d - SPLIT)

    in1 = is1 & (rr2d < M)
    in2 = (~is1) & (rr2d < M)

    v1 = tl.load(p1, mask=in1, other=0.0)
    v2 = tl.load(p2, mask=in2, other=0.0)
    val = tl.where(in1, v1, v2)

    po = out + rr2d * B + bb2d
    tl.store(po, val, mask=(rr2d < M) & (bb2d < B))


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
    is1 = b < SPLIT
    in1 = is1 & (rb < Bt)
    in2 = (~is1) & (rb < Bt)

    src1 = tl.where(in1, b, 0)
    src2 = tl.where(in2, b - SPLIT, 0)
    p1 = x1 + tl.broadcast_to(src1, (MB, NB)) * M + mrow
    p2 = x2 + tl.broadcast_to(src2, (MB, NB)) * M + mrow
    mask1 = in1[None, :] & (mrow < M)
    mask2 = in2[None, :] & (mrow < M)
    v1 = tl.load(p1, mask=mask1, other=0.0)
    v2 = tl.load(p2, mask=mask2, other=0.0)
    val = tl.where(mask1, v1, v2)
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
            out = torch.empty((M1, Bt), device=x1.device, dtype=x1.dtype)
            MB = 64
            NB = 64
            grid_m = triton.cdiv(M1, MB)
            grid_n = triton.cdiv(Bt, NB)
            _cat_t_dim0_kernel[(grid_m, grid_n)](x1, x2, out, Bt, M1, B1, MB=MB, NB=NB)
            return out

        B = x1.shape[0]
        SPLIT = x1.shape[1]
        D = x2.shape[1]
        M = SPLIT + D
        out = torch.empty((M, B), device=x1.device, dtype=x1.dtype)
        BS = triton.next_power_of_2(M)
        BD = triton.next_power_of_2(B)
        _cat_t_dim1_kernel[(1,)](x1, x2, out, B, M, SPLIT, BS=BS, BD=BD)
        return out
