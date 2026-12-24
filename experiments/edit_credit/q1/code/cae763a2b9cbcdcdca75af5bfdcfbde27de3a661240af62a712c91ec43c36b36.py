import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cast_kernel(X, Out, N, clamp_min, clamp_max, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    for start in range(0, N, BLOCK * num_progs):
        offs = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        x = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
        idx = tl.cast(x, tl.int32)
        tl.store(Out + offs, idx, mask=mask)


@triton.jit
def _gather_kernel(Table, Idx, Out, N, embedding_dim, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    dim_offs = tl.arange(0, BLOCK)
    dim_mask = dim_offs < embedding_dim
    for row in range(tl.program_id(0), N, num_progs):
        idx = tl.load(Idx + row)
        vals = tl.load(Table + idx * embedding_dim + dim_offs, mask=dim_mask)
        tl.store(Out + row * embedding_dim + dim_offs, vals, mask=dim_mask)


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
        _clamp_cast_kernel[(256,)](
            x, idx, n, self.clamp_min, self.clamp_max,
            BLOCK=1024,
        )
        out = torch.empty((x.shape[0], x.shape[1], self.embedding_dim),
                          dtype=self.embedding.weight.dtype, device=x.device)
        _gather_kernel[(256,)](
            self.embedding.weight, idx, out, n, self.embedding_dim,
            BLOCK=triton.next_power_of_2(self.embedding_dim),
        )
        return out
