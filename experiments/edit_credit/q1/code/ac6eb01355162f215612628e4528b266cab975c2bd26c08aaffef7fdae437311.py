import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(weight_ptr, indices_ptr, bias_ptr, out_ptr,
                          N, D, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(indices_ptr + row)
    base = weight_ptr + idx.to(tl.int64) * D
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    vals = tl.load(base + offs, mask=mask)
    bias = tl.load(bias_ptr + offs, mask=mask)
    out = vals + bias
    tl.store(out_ptr + row.to(tl.int64) * D + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.add_value_shape = tuple(add_value_shape)

    def forward(self, x, indices):
        N, D = indices.shape
        out = torch.empty((N, D), dtype=self.embedding.weight.dtype,
                          device=indices.device)
        _embedding_add_kernel[(N,)](
            self.embedding.weight, indices, self.add_value, out,
            N, D, BLOCK_SIZE=triton.next_power_of_2(D),
        )
        return out
