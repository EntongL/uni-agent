import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_add_kernel(
    W, AV, IND, OUT,
    E,
    BLOCK_SIZE: tl.constexpr,
):
    # pid0 = token position t in [0, B*S) ; pid1 = embedding dim chunk d in [0, E)
    t = tl.program_id(0)
    d = tl.program_id(1)
    idx = tl.load(IND + t)
    base = t * E + d
    offs = tl.arange(0, BLOCK_SIZE)
    val = tl.load(W + idx * E + d + offs)
    add = tl.load(AV + d + offs)
    tl.store(OUT + base + offs, val + add)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        B, S = indices.shape
        E = self.add_value.shape[0]
        out = torch.empty((B, S, E), device=indices.device, dtype=self.add_value.dtype)
        grid = (B * S, E)
        _emb_add_kernel[grid](
            self.embedding.weight, self.add_value, indices, out,
            E,
            BLOCK_SIZE=1,
        )
        return out
