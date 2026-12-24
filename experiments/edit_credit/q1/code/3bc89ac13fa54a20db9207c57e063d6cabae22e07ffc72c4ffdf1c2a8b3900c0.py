import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embedding_all_kernel(
    weight_ptr,   # *T  (num_embeddings, embedding_dim) row-major
    idx_ptr,      # *i  (batch_size,)
    out_ptr,      # *i1 (batch_size,) bool as int8
    embedding_dim,  # int32
):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)

    offs = tl.arange(0, 32)
    dim_mask = offs < embedding_dim
    # gather emb[row, j] = weight[idx, j] for j in [0, embedding_dim)
    base = weight_ptr + idx * embedding_dim + offs
    vals = tl.load(base, mask=dim_mask)
    # count nonzero among the embedding_dim elements (masked lanes contribute 0)
    nz = tl.where(dim_mask, (vals != 0).to(tl.int32), 0)
    cnt = tl.sum(nz, 0)
    allnz = (cnt == embedding_dim).to(tl.int8)
    tl.store(out_ptr + row, allnz)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        x = x.contiguous()
        weight = self.weight.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.bool)
        embedding_dim = self.embedding_dim
        _embedding_all_kernel[(x.shape[0],)](
            weight, x, out, embedding_dim
        )
        return out
