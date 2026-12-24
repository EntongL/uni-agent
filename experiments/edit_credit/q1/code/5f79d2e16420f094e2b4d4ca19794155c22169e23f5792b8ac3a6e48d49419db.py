import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_select_kernel(weight_ptr, idx_ptr, out_ptr, S, K, D,
                         BS: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr):
    b = tl.program_id(0)
    i = tl.arange(0, BS)
    j = tl.arange(0, BK)
    e = tl.arange(0, BD)
    iptr = idx_ptr + b * K + j
    ip = tl.load(iptr, mask=(j < K), other=0)
    ipr = tl.reshape(ip, (1, BK, 1))
    ipm = tl.where(j < K, ipr, -1)
    ipb = tl.broadcast_to(ipm, (BS, BK, BD))
    ipbr = tl.reshape(ip, (1, BK, 1))
    base = (iptr + ip * D)
    base2 = tl.reshape(base, (1, BK, 1))
    base2 = tl.where(ipm == -1, 0, base2)
    row3 = (b * S + i)
    row3 = tl.where(ipb == -1, 0, row3)
    rowb = tl.broadcast_to(row3, (BS, BK, BD))
    e3 = tl.where(ipb == -1, 0, e)
    eb = tl.broadcast_to(e3, (BS, BK, BD))
    baseb = tl.broadcast_to(base2, (BS, BK, BD))
    srcptr = rowb + eb + baseb
    row = (b * S + i)
    sel = (ipbr == row)
    val = tl.load(weight_ptr + srcptr, mask=sel, other=0.0)
    outrow = (b * K + j) * D + e
    tl.store(out_ptr + outrow, val)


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
        BS = triton.next_power_of_2(S)
        BK = triton.next_power_of_2(K)
        BD = triton.next_power_of_2(D)
        E = self.embedding.weight
        out = torch.empty((B, K, D), dtype=x.dtype, device=x.device)
        _embed_select_kernel[(B,)](E, x, out, S, K, D, BS=BS, BK=BK, BD=BD)
        return out
