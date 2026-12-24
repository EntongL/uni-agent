import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embed_all_kernel(
    weight_ptr,      # *T  (num_embeddings, embedding_dim)
    idx_ptr,         # *i  (batch_size,)
    out_ptr,         # *i1 (batch_size,)  bool as int8
    embedding_dim,   # int32
    num_embeddings,  # int32
):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)

    offs = tl.arange(0, 32)
    # mask over embedding_dim
    dim_mask = offs < embedding_dim
    # gather weight[idx, j] for j in [0, embedding_dim)
    # weight is row-major (num_embeddings, embedding_dim)
    base = weight_ptr + idx.to(tl.int64) * embedding_dim + offs
    vals = tl.load(base, mask=dim_mask, other=0)
    # all elements nonzero?
    nz = (vals != 0).to(tl.int8)
    allnz = tl.min(nz, 0)  # 1 if every dim element nonzero else 0
    tl.store(out_ptr + row, allnz.to(tl.int8))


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
        num_embeddings = self.num_embeddings
        _embed_all_kernel[(x.shape[0],)](
            weight, x, out,
            embedding_dim, num_embeddings,
        )
        return out
