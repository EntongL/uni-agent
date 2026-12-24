import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_stack_kernel(emb_ptr, idx_ptr, out_ptr, n_idx, dim,
                            BLOCK_IDX: tl.constexpr, BLOCK_DIM: tl.constexpr):
    i = tl.program_id(0)
    d = tl.program_id(1)
    idx = tl.load(idx_ptr + i)
    dim_off = d * BLOCK_DIM + tl.arange(0, BLOCK_DIM)
    val = tl.load(emb_ptr + idx * dim + dim_off,
                  mask=dim_off < dim, other=0.0)
    tl.store(out_ptr + i * dim + dim_off, val, mask=dim_off < dim)


@triton.jit
def _embedding_cat_kernel(emb_ptr, idx_ptr, out_ptr, n_idx, dim,
                          BLOCK_IDX: tl.constexpr, BLOCK_DIM: tl.constexpr):
    i = tl.program_id(0)
    d = tl.program_id(1)
    idx = tl.load(idx_ptr + i)
    dim_off = d * BLOCK_DIM + tl.arange(0, BLOCK_DIM)
    val = tl.load(emb_ptr + idx * dim + dim_off,
                  mask=dim_off < dim, other=0.0)
    tl.store(out_ptr + i * dim + dim_off, val, mask=dim_off < dim)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, inputs):
        super(ModelNew, self).__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.inputs = inputs

    def forward(self, x):
        x = x.contiguous()
        idx = x.to(torch.int32).contiguous()
        n_idx = idx.shape[0]
        dim = self.embedding_dim
        emb_weight = self.embedding.weight
        out = torch.empty((n_idx, dim), dtype=emb_weight.dtype,
                          device=emb_weight.device)
        block_dim = max(16, triton.next_power_of_2(dim))
        grid = (n_idx, (dim + block_dim - 1) // block_dim)
        if self.inputs == "stack":
            _embedding_stack_kernel[grid](
                emb_weight, idx, out, n_idx, dim,
                BLOCK_IDX=1, BLOCK_DIM=block_dim)
        else:
            _embedding_cat_kernel[grid](
                emb_weight, idx, out, n_idx, dim,
                BLOCK_IDX=1, BLOCK_DIM=block_dim)
        return out
