import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_clip_kernel(W, x, out, B, D, E, max_norm,
                     PT: tl.constexpr, TILE: tl.constexpr):
    offs = tl.arange(0, TILE)
    offs_b = tl.arange(0, PT)
    valid_b = offs_b < B
    b0 = tl.where(valid_b, offs_b, 0)
    idx_b = tl.load(x + b0, mask=valid_b, other=0)
    for it in range(0, D, TILE):
        offs_d = it + offs
        valid_d = offs_d < D
        row = idx_b[:, None] * D + offs_d[None, :]
        val = tl.load(W + row, mask=valid_b[:, None] & valid_d[None, :])
        val = tl.minimum(val, max_norm)
        optr = b0[:, None] * D + offs_d[None, :]
        tl.store(out + optr, val, mask=valid_b[:, None] & valid_d[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.max_norm = max_norm
        self.W = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        nn.init.normal_(self.W)

    def forward(self, x):
        D = self.embedding_dim
        E = self.num_embeddings
        B = x.shape[0]
        max_norm = self.max_norm
        x = x.to(torch.long)
        out = torch.empty((B, D), device=x.device, dtype=self.W.dtype)
        tile = triton.next_power_of_2(max(D, 1))
        pt = triton.next_power_of_2(max(B, 1))
        _emb_clip_kernel[(1,)](self.W, x, out, B, D, E, max_norm,
                               PT=pt, TILE=tile)
        return out
