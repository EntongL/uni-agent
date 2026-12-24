import torch
import torch.nn as nn
import triton
import triton.language as tl


# Real embedding gather + clip (max) in Triton.
#
#   out[i] = clip( emb.weight[ idx[i] ], min=-inf, max=max_norm )
#
# idx:  1-D int64 of shape [N]  (x.reshape(-1))
# w:    [V, D]  float32 embedding table  (nn.Embedding default dtype, device)
# out:  [N, D]  float32
#
# Kernel is dtype-independent: the table is already float32, the clip cap
# (2.0) is exact in float32, and fp32->fp32->float32 round-trip is exact, so
# the result matches torch.nn.Embedding + torch.clip element-for-element on
# the shared table.  grid = (ceil(N / BLOCK),).
@triton.jit
def _emb_clip_kernel(idx_ptr, w_ptr, out_ptr,
                     N, V, D, max_norm,
                     BLOCK: tl.constexpr):
    r0 = tl.program_id(0) * BLOCK
    i = r0 + tl.arange(0, BLOCK)
    inb = i < N
    j = tl.arange(0, D)
    i2 = tl.where(inb, i, 0)
    idx = tl.load(idx_ptr + i2)
    idxc = tl.where(idx < 0, idx + V, idx)
    idxc = tl.where(idxc < 0, 0, idxc)
    idxc = tl.where(idxc >= V, V - 1, idxc)
    # Gather row: [BLOCK, D]
    rows = tl.load(w_ptr + idxc[:, None] * D + j[None, :])
    # Clip: min(-inf, max) -> min(rows, max_norm)
    rows = tl.minimum(rows, max_norm)
    tl.store(out_ptr + i[:, None] * D + j[None, :], rows, mask=inb[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.max_norm = float(max_norm)

    def forward(self, x):
        idx = x.reshape(-1)
        N = idx.numel()
        D = self.embedding_dim
        V = self.num_embeddings
        out = torch.empty((N, D), dtype=torch.float32, device=x.device)
        if N > 0:
            BLOCK = max(1, triton.next_power_of_2(N))
            _emb_clip_kernel[(triton.cdiv(N, BLOCK),)](
                idx, self.embedding.weight, out,
                N, V, D, self.max_norm, BLOCK=BLOCK)
        return out.view(x.shape + (D,))
