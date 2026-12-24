import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_sin_clamp_kernel(x, weight, out,
                                batch_size, embedding_dim,
                                max_norm,
                                BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(x + row)
    base = row * embedding_dim
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < embedding_dim
    vals = tl.load(weight + idx * embedding_dim + offs, mask=mask)
    vals = tl.sin(vals)
    vals = tl.clamp(vals, -max_norm, max_norm)
    tl.store(out + base + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, max_norm):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.max_norm = max_norm
        self.embedding_layer = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding_layer.weight.data.uniform_(-1.0, 1.0)

    def forward(self, x):
        batch_size = x.shape[0]
        out = torch.empty((batch_size, self.embedding_dim),
                          device=x.device, dtype=self.embedding_layer.weight.dtype)
        BLOCK_SIZE = triton.next_power_of_2(self.embedding_dim)
        _embedding_sin_clamp_kernel[(batch_size,)](
            x, self.embedding_layer.weight, out,
            batch_size, self.embedding_dim,
            self.max_norm,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
