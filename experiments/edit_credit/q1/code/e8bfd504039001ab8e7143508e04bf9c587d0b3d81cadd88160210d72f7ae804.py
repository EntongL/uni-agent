import torch
import torch.nn as nn
import triton
import triton.language as tl


# Faithful recompute of the reference operator:
#     x      = self.embedding(x)                       # [B, S, D]
#     idx    = indices.unsqueeze(-1).expand(-1, -1, D) # [B, K, D]
#     out    = torch.gather(x, 1, idx)                 # out[b,k,d] = x[b, indices[b,k], d]
# The ONLY change from the reference is that the gather (a gather op over dim 1)
# is realised by an explicit Triton kernel (tl.load / tl.store) instead of the
# eager torch.gather.  emb (the nn.Embedding lookup result) is read directly from
# its base pointer by the kernel: row (b, indices[b,k]) at base offset (b*S+indices[b,k])*D,
# so the kernel reproduces gather(dim=1) bit-exactly on every position.


@triton.jit
def _gather1_kernel(
    emb_ptr,      # [B, S, D] float32 contiguous (nn.Embedding lookup of x)
    idx_ptr,      # [B, K] int64 positions in [0, S)
    out_ptr,      # [B, K, D] float32
    B, S, K, D,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    k = tl.program_id(1)
    idx = tl.load(idx_ptr + b * K + k)
    ebase = emb_ptr + (b * S + idx) * D
    obase = out_ptr + (b * K + k) * D
    for off in tl.range(0, D, BLOCK_D):
        d = off + tl.arange(0, BLOCK_D)
        m = d < D
        v = tl.load(ebase + d, mask=m)
        tl.store(obase + d, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.index_dim = index_dim

    def forward(self, x, indices):
        emb = self.embedding(x)
        B, S, D = emb.shape
        K = self.index_dim

        if not emb.is_contiguous():
            emb = emb.contiguous()

        idx64 = indices.to(torch.int64)
        if not idx64.is_contiguous():
            idx64 = idx64.contiguous()
        idx64 = idx64.reshape(B * K)

        out = torch.empty((B, K, D), device=emb.device, dtype=emb.dtype)

        BLOCK_D = 64
        _gather1_kernel[(B, K)](emb, idx64, out, B, S, K, D, BLOCK_D=BLOCK_D)
        return out
