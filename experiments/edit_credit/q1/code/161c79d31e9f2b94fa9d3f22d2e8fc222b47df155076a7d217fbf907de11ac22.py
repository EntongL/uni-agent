import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_clip_kernel(W, idx, out,
                     E, D, max_norm,
                     TILE: tl.constexpr):
    pid = tl.program_id(0)
    d = tl.arange(0, TILE)
    row = idx[pid]
    wptr = W + row * D + d
    val = tl.load(wptr)
    val = tl.minimum(val, max_norm)
    optr = out + pid * D + d
    tl.store(optr, val)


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
        tile = triton.next_power_of_2(D)
        _emb_clip_kernel[(B,)](self.W, x, out, E, D, max_norm, TILE=tile)
        return out
