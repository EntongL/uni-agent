import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_ceil_clamp_kernel(embedding_weight, indices, output,
                                 embedding_dim,
                                 max_val,
                                 block_size: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(indices + row)
    base = embedding_weight + idx * embedding_dim
    block_start = tl.program_id(1) * block_size
    offsets = block_start + tl.arange(0, block_size)
    mask = offsets < embedding_dim
    vals = tl.load(base + offsets, mask=mask)
    vals = tl.ceil(vals)
    vals = tl.minimum(vals, max_val)
    tl.store(output + row * embedding_dim + offsets, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_val):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding_dim = embedding_dim
        self.max_val = max_val

    def forward(self, x):
        batch_size = x.shape[0]
        embedding_dim = self.embedding_dim
        output = torch.empty((batch_size, embedding_dim),
                             device=x.device, dtype=self.embedding.weight.dtype)
        block_size = 16
        grid = (batch_size, triton.cdiv(embedding_dim, block_size))
        _embedding_ceil_clamp_kernel[grid](
            self.embedding.weight, x, output,
            embedding_dim,
            self.max_val,
            block_size=block_size,
        )
        return output
