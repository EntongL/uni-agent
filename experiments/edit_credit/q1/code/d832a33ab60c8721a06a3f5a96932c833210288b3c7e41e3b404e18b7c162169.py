import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(
    weight_ptr,   # *T  (num_embeddings, embedding_dim) row-major
    idx_ptr,      # *i  (batch_size,)
    emb_ptr,      # *T  (batch_size, embedding_dim) out, same dtype as weight
    embedding_dim,  # int32
):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    offs = tl.arange(0, 32)
    dim_mask = offs < embedding_dim
    base = weight_ptr + idx * embedding_dim + offs
    vals = tl.load(base, mask=dim_mask)
    tl.store(emb_ptr + row * embedding_dim + offs, vals, mask=dim_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        x = x.contiguous()
        weight = self.weight.contiguous()
        embedding_dim = self.embedding_dim
        emb = torch.empty(
            (x.shape[0], embedding_dim), device=x.device, dtype=weight.dtype
        )
        _embedding_gather_kernel[(x.shape[0],)](
            weight, x, emb, embedding_dim
        )
        return torch.all(emb, dim=1)
