import torch
import torch.nn as nn
import triton
import triton.language as tl


# Single fused Triton kernel realising the reference operator
#     out[b, k, d] = W[ x[b, indices[b,k]], d ]      (W = self.embedding.weight)
# by reading the embedding weight row directly (no separate nn.Embedding call,
# no eager gather).  x / indices are the contiguous input tensors passed straight
# to the kernel; the kernel gathers W's rows and writes the [B, K, D] result.


@triton.jit
def _emb_gather_kernel(
    w_ptr,      # [V, D] float32 embedding weight, contiguous
    x_ptr,      # [B, S] token ids, contiguous
    idx_ptr,    # [B, K] positions in [0, S), contiguous
    out_ptr,    # [B, K, D] float32
    S, K, D,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    k = tl.program_id(1)
    ipos = tl.load(idx_ptr + b * K + k)
    tok = tl.load(x_ptr + b * S + ipos)
    wrow = w_ptr + tok * D
    orow = out_ptr + (b * K + k) * D
    for off in tl.range(0, D, BLOCK_D):
        d = off + tl.arange(0, BLOCK_D)
        m = d < D
        v = tl.load(wrow + d, mask=m)
        tl.store(orow + d, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.index_dim = index_dim

    def forward(self, x, indices):
        w = self.embedding.weight
        B, S = x.shape
        K = self.index_dim
        D = self.embedding.embedding_dim
        out = torch.empty((B, K, D), device=w.device, dtype=w.dtype)
        BLOCK_D = 64
        _emb_gather_kernel[(B, K)](w, x, indices, out, S, K, D, BLOCK_D=BLOCK_D)
        return out
