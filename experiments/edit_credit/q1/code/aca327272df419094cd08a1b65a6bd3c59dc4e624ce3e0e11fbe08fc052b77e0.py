import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(weight_ptr, tok_ptr, ind_ptr, out_ptr,
                             B, S, K, D,
                             BZ: tl.constexpr, KZ: tl.constexpr, DZ: tl.constexpr):
    bz = tl.arange(0, BZ)
    kz = tl.arange(0, KZ)
    dz = tl.arange(0, DZ)
    bmask = bz < B
    kmask = kz < K
    dmask = dz < D
    tok = tl.load(tok_ptr + bz * S + kz, mask=bmask & kmask, other=0)
    idx = tl.load(ind_ptr + bz * K + kz, mask=bmask & kmask, other=0)
    src_off = tok[:, None, None] * D + dz[None, None, :]
    dst_off = (bz[:, None, None] * K + kz[None, :, None]) * D + dz[None, None, :]
    src_mask = (bmask & kmask)[:, :, None] & dmask[None, None, :]
    dst_mask = (bmask & kmask)[:, :, None] & dmask[None, None, :]
    v = tl.load(weight_ptr + src_off, mask=src_mask)
    tl.store(out_ptr + dst_off, v, mask=dst_mask)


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
        E = self.embedding.weight
        out = torch.empty((B, K, D), dtype=E.dtype, device=E.device)
        BZ = triton.next_power_of_2(B)
        KZ = triton.next_power_of_2(K)
        DZ = triton.next_power_of_2(D)
        _embedding_gather_kernel[(1,)](E, x, indices, out, B, S, K, D,
                                       BZ=BZ, KZ=KZ, DZ=DZ)
        return out
