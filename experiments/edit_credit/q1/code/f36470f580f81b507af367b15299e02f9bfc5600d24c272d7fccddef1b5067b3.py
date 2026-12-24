import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cast_kernel(X, Out, N, clamp_min, clamp_max, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
    idx = tl.cast(x, tl.int32)
    tl.store(Out + offs, idx, mask=mask)


@triton.jit
def _gather_kernel(Table, Idx, Out, embedding_dim, BLOCK_IDX: tl.constexpr, BLOCK_DIM: tl.constexpr):
    pid = tl.program_id(0)
    idx = tl.load(Idx + pid)
    dim_offs = tl.arange(0, BLOCK_DIM)
    mask = dim_offs < embedding_dim
    vals = tl.load(Table + idx * embedding_dim + dim_offs, mask=mask)
    tl.store(Out + pid * embedding_dim + dim_offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        idx = torch.empty(x.shape, dtype=torch.int32, device=x.device)
        _clamp_cast_kernel[(1,)](
            x, idx, n, self.clamp_min, self.clamp_max,
            BLOCK=triton.next_power_of_2(n),
        )
        out = torch.empty((x.shape[0], x.shape[1], self.embedding_dim),
                          dtype=self.embedding.weight.dtype, device=x.device)
        dim_block = triton.next_power_of_2(self.embedding_dim)
        _gather_kernel[(n,)](
            self.embedding.weight, idx, out, self.embedding_dim,
            BLOCK_IDX=1, BLOCK_DIM=dim_block,
        )
        return out
