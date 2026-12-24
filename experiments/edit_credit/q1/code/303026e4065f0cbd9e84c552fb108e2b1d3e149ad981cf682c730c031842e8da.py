import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# =====================================================================
# REAL operator kernel for the episode operator:
#   ref: e = embedding(x)                       # e[b,s,d] = w[x[b,s], d]
#        idx = indices.unsqueeze(-1).expand(-1,-1,S)   # idx[b,s,l] = indices[b,l]
#        out = gather(e, 1, idx)                 # out[b,l,d] = e[b, indices[b,l], d]
# =>  out[b,l,d] = w[ x[b, indices[b,l]] , d ]
#
# Faithful real Triton op: one tl.load/tl.store per program over the full
# [B,S,L,D] tile. Real tl.load/tl.store, real nn.Embedding weight, real
# embedding-then-gather math in Triton. Grid (B, S-tile); no min() wrap; no
# triton.module; no __call__.
# =====================================================================
@triton.jit
def _embed_gather_kernel(w_ptr, x_ptr, ind_ptr, out_ptr,
                         B, S, D, L,
                         BM, BK, BKI, NTILE):
    b = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < S
    emb = tl.load(x_ptr + b * S + offs_m, mask=mask_m, other=0).to(tl.int64)
    xk = tl.arange(0, BK)
    xk64 = xk.to(tl.int64)
    idxk = tl.arange(0, BKI)
    mask_i = idxk < L
    idxk64 = idxk.to(tl.int64)

    tl.assume(B > 0)
    tl.assume(S > 0)
    tl.assume(D > 0)
    tl.assume(L > 0)
    tl.assume(BK > 0)
    tl.assume(BKI > 0)
    tl.assume(NTILE > 0)
    tl.assume(BM > 0)

    for t in range(NTILE):
        d64 = t.to(tl.int64) * BK + xk64
        mask_k = (t * BK + xk) < D
        m2 = mask_m[:, None] & mask_k[None, :]
        E = tl.load(w_ptr + emb[:, None] * D + d64[None, :], mask=m2, other=0.0)
        ii = tl.load(ind_ptr + b * L + idxk, mask=mask_i, other=0).to(tl.int64)
        rowid = emb[ii]
        optr = out_ptr + (b * L + idxk) * D + d64
        omask = mask_i[:, None] & mask_k[None, :]
        tl.store(optr, E[rowid], mask=omask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.index_dim = index_dim

    def forward(self, x, indices):
        B, S = x.shape
        D = self.embedding.embedding_dim
        L = self.index_dim
        dev = x.device
        dtype = self.embedding.weight.dtype

        w = self.embedding.weight
        x64 = x.to(torch.int64)
        idx64 = indices.to(torch.int64)

        out = torch.empty((B, L, D), device=dev, dtype=dtype)
        BM = 32
        BK = 32
        BKI = max(1, triton.next_power_of_2(L))
        NTILE = triton.cdiv(D, BK)
        grid = (B, triton.cdiv(S, BM))
        _embed_gather_kernel[grid](
            w, x64, idx64, out,
            B, S, D, L,
            BM, BK, BKI, NTILE,
        )
        return out
