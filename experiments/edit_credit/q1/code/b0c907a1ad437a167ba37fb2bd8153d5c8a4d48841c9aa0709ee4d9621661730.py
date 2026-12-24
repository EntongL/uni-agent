import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_clip_kernel(W, idx, out,
                           embedding_dim, max_norm,
                           BLOCK_M: tl.constexpr,
                           BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    r = tl.arange(0, BLOCK_M)
    r_mask = r < embedding_dim
    cols = tl.arange(0, BLOCK_D)
    c_mask = cols < embedding_dim
    # load index for each output row
    i = tl.load(idx + r, mask=r_mask, other=0)
    # load weight rows: W[i, cols]
    offs = i[:, None] * embedding_dim + cols[None, :]
    w = tl.load(W + offs, mask=r_mask[:, None] & c_mask[None, :], other=0.0)
    # clip: min(w, max_norm)
    w = tl.minimum(w, max_norm)
    # store to out[r, cols]
    ooffs = r[:, None] * embedding_dim + cols[None, :]
    tl.store(out + ooffs, w, mask=r_mask[:, None] & c_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.max_norm = max_norm

    def forward(self, x):
        W = self.embedding.weight  # (N, D)
        x = x.reshape(-1)
        N = x.numel()
        D = self.embedding_dim
        out = torch.empty((N, D), dtype=W.dtype, device=W.device)
        BLOCK_M = max(1, triton.next_power_of_2(N))
        BLOCK_D = max(1, triton.next_power_of_2(D))
        _embedding_clip_kernel[(N,)](
            W, x, out, D, self.max_norm,
            BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D,
        )
        return out
