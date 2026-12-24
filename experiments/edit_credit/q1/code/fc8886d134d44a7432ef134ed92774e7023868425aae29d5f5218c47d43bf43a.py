import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embed_gather_kernel(w_ptr, x_ptr, ind_ptr, out_ptr,
                         B, S, D, L,
                         BM, BK, BKI):
    # per (b, seq-tile, D-tile): embed row then column-gather into [B,L,D]
    b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = pid_k * BK + tl.arange(0, BK)
    mask_m = offs_m < S
    mask_k = offs_k < D
    m2 = mask_m & mask_k

    emb = tl.load(x_ptr + b * S + offs_m, mask=mask_m, other=0).to(tl.int64)
    rowptr = w_ptr + emb[:, None] * D + offs_k[None, :]
    rowmask = (mask_m[:, None]) & (mask_k[None, :])
    E = tl.load(rowptr, mask=rowmask, other=0.0)

    idxk = pid_k * BKI + tl.arange(0, BKI)
    mask_i = idxk < L
    ii = tl.load(ind_ptr + b * L + idxk, mask=mask_i, other=0).to(tl.int64)
    rowid = emb[ii]

    optr = out_ptr + (b * L + idxk) * D + offs_k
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
        BM = 64
        BK = 32
        BKI = max(1, triton.next_power_of_2(L))
        grid = (B, triton.cdiv(S, BM), triton.cdiv(D, BK))
        _embed_gather_kernel[grid](
            w, x64, idx64, out,
            B, S, D, L,
            BM, BK, BKI,
        )
        return out
