import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(weight, indices, out, embedding_dim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(indices + row)
    cols = tl.arange(0, BLOCK)
    mask = cols < embedding_dim
    vals = tl.load(weight + idx * embedding_dim + cols, mask=mask, other=0.0)
    tl.store(out + row * embedding_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs

    def forward(self, x):
        weight = self.embedding.weight
        indices = x.reshape(-1)
        num_rows = indices.shape[0]
        embedding_dim = weight.shape[1]
        out = torch.empty((num_rows, embedding_dim),
                          dtype=weight.dtype, device=weight.device)
        BLOCK = triton.next_power_of_2(embedding_dim)
        _embedding_kernel[(num_rows,)](
            weight, indices, out, embedding_dim, BLOCK=BLOCK,
        )
        return out
