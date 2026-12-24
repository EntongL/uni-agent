import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(emb_ptr, idx_ptr, out_ptr, dim,
                             BLOCK_DIM: tl.constexpr):
    i = tl.program_id(0)
    d = tl.program_id(1)
    idx = tl.load(idx_ptr + i)
    dim_off = d * BLOCK_DIM + tl.arange(0, BLOCK_DIM)
    mask = dim_off < dim
    val = tl.load(emb_ptr + idx * dim + dim_off, mask=mask, other=0.0)
    tl.store(out_ptr + i * dim + dim_off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.inputs = inputs

    def forward(self, x):
        idx = x
        n_idx = x.shape[0]
        dim = self.embedding.embedding_dim
        out = torch.empty((n_idx, dim), device=x.device,
                          dtype=self.embedding.weight.dtype)
        grid = (n_idx, 1)
        _embedding_gather_kernel[grid](
            self.embedding.weight, idx, out, dim,
            BLOCK_DIM=triton.next_power_of_2(dim))
        return out
