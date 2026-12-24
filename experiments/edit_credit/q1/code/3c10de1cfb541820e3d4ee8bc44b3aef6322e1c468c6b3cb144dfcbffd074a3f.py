import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_relu_kernel(indices, weight, output,
                           batch_size, embedding_dim,
                           scale_factor,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col_block_start = tl.program_id(1)
    idx = tl.load(indices + row)
    cols = col_block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < embedding_dim
    vals = tl.load(weight + idx * embedding_dim + cols, mask=mask)
    vals = tl.maximum(vals, 0) * scale_factor
    tl.store(output + row * embedding_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, num_embeddings, embedding_dim, scale_factor):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.scale_factor = scale_factor
        self.embedding_dim = embedding_dim

    def forward(self, x):
        batch_size = x.shape[0]
        output = torch.empty((batch_size, self.embedding_dim),
                             device=x.device, dtype=self.embedding.weight.dtype)
        BLOCK_SIZE = 64
        grid = (batch_size, triton.cdiv(self.embedding_dim, BLOCK_SIZE))
        _embedding_relu_kernel[grid](x, self.embedding.weight, output,
                                     batch_size, self.embedding_dim,
                                     self.scale_factor,
                                     BLOCK_SIZE=BLOCK_SIZE)
        return output
