import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mat_E_kernel(weight_ptr, x_ptr, e_ptr, D,
                  BD: tl.constexpr):
    t = tl.program_id(0)
    e = tl.load(x_ptr + t)
    offs = tl.arange(0, BD)
    m = offs < D
    v = tl.load(weight_ptr + e * D + offs, mask=m)
    tl.store(e_ptr + t * D + offs, v, mask=m)


@triton.jit
def _gather_k_kernel(e_ptr, ind_ptr, o_ptr, S, K, D,
                     BS: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr):
    b = tl.program_id(0)
    s = tl.arange(0, BS)
    k = tl.arange(0, BK)
    d = tl.arange(0, BD)
    sel = (s[None, :, None] == k[:, None, None])
    src = tl.load(e_ptr + (b * S + s) * D + d[None, None, :], mask=sel, other=0.0)
    dst = tl.load(ind_ptr + b * K + k[:, None, None], mask=sel, other=0)
    res = tl.gather(src, dst, axis=1)
    tl.store(o_ptr + (b * K + k) * D + d[None, :, None], res)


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
        E = torch.empty((B, S, D), dtype=W.dtype, device=W.device)
        BS = triton.next_power_of_2(S)
        BK = triton.next_power_of_2(K)
        BD = triton.next_power_of_2(D)
        _mat_E_kernel[(S,)](W, x, E, D, BD=BD)
        out = torch.empty((B, K, D), dtype=W.dtype, device=W.device)
        _gather_k_kernel[(B,)](E, indices, out, S, K, D, BS=BS, BK=BK, BD=BD)
        return out
