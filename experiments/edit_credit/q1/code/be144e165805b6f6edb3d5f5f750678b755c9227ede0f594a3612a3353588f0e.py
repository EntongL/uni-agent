import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_mat_kernel(weight_ptr, x_ptr, e_ptr, D,
                      BLOCK: tl.constexpr):
    t = tl.program_id(0)
    idx = tl.load(x_ptr + t)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    val = tl.load(weight_ptr + idx * D + offs, mask=m)
    tl.store(e_ptr + t * D + offs, val, mask=m)


@triton.jit
def _gather_select_kernel(e_ptr, ind_ptr, o_ptr, S, K, D,
                          BK: tl.constexpr, BD: tl.constexpr):
    b = tl.program_id(0)
    pos = tl.arange(0, BK)
    d = tl.arange(0, BD)
    pmask = pos < K
    dmask = d < D
    idx = tl.load(ind_ptr + b * K + pos, mask=pmask, other=0)
    sel = (pos[None, :, None] == idx[None, :, None]) & pmask[:, None, None] & dmask[None, None, :]
    src = tl.load(e_ptr + ((b * S + pos)[:, None, None]) * D + d[None, None, :],
                  mask=sel, other=0.0)
    src = tl.gather(src, idx[None, :, None], axis=1)
    tl.store(o_ptr + (b * K + pos) * D + d[None, None, :], src,
             mask=pmask[:, None, None] & dmask[None, None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.index_dim = index_dim
        self.emb_dim = embedding_dim

    def forward(self, x, indices):
        B, S = x.shape
        D = self.emb_dim
        K = self.index_dim
        W = self.embedding.weight
        E = torch.empty((B, S, D), dtype=x.dtype, device=x.device)
        out = torch.empty((B, K, D), dtype=x.dtype, device=x.device)
        BK = triton.next_power_of_2(K)
        BD = triton.next_power_of_2(D)
        _embed_mat_kernel[(B * S,)](W, x, E, D, BLOCK=BD)
        _gather_select_kernel[(B,)](E, indices, out, S, K, D, BK=BK, BD=BD)
        return out
