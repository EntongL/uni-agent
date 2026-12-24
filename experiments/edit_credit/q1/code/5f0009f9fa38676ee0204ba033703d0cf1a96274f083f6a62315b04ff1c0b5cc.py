import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_fmod_kernel(embed_weight, indices, out,
                           embedding_dim,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(indices + row)
    block_start = tl.program_id(1) * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < embedding_dim
    base = embed_weight + idx * embedding_dim
    vals = tl.load(base + offsets, mask=mask)
    result = tl.fmod(vals, 2.0)
    out_base = out + row * embedding_dim
    tl.store(out_base + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x.shape[0], self.embedding_dim),
                          device=x.device, dtype=self.embedding.weight.dtype)
        BLOCK_SIZE = 128
        num_blocks = triton.cdiv(self.embedding_dim, BLOCK_SIZE)
        _embedding_fmod_kernel[(x.shape[0], num_blocks)](
            self.embedding.weight, x, out, self.embedding_dim,
            BLOCK_SIZE=BLOCK_SIZE)
        return out
