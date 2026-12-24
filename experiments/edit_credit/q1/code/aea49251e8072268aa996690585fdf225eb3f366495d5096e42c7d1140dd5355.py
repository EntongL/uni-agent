import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_sin_clamp_kernel(indices, weight, output,
                            batch_size, embedding_dim,
                            max_norm):
    row = tl.program_id(0)
    idx = tl.load(indices + row)
    emb_start = idx * embedding_dim
    cols = tl.arange(0, embedding_dim)
    vals = tl.load(weight + emb_start + cols)
    vals = tl.sin(vals)
    vals = tl.clamp(vals, -max_norm, max_norm)
    tl.store(output + row * embedding_dim + cols, vals)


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
        embedding_dim = self.embedding_dim
        output = torch.empty((batch_size, embedding_dim),
                             device=x.device,
                             dtype=self.embedding_layer.weight.dtype)
        _embed_sin_clamp_kernel[(batch_size,)](
            x, self.embedding_layer.weight, output,
            batch_size, embedding_dim,
            self.max_norm,
        )
        return output
