import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embed_kernel(X, Table, Out, N, clamp_min, clamp_max, embedding_dim,
                        BLOCK_N: tl.constexpr, BLOCK_DIM: tl.constexpr):
    num_progs = tl.num_programs(0)
    d = tl.arange(0, BLOCK_DIM)
    d_mask = d < embedding_dim
    for start in range(0, N, BLOCK_N * num_progs):
        offs = start + tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs < N
        x = tl.load(X + offs, mask=n_mask, other=0)
        idx = tl.cast(tl.minimum(tl.maximum(x, clamp_min), clamp_max), tl.int32)
        vals = tl.load(Table + idx * embedding_dim + d, mask=d_mask, other=0)
        tl.store(Out + offs * embedding_dim + d, vals, mask=n_mask & d_mask)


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
        out = torch.empty((x.shape[0], x.shape[1], self.embedding_dim),
                          dtype=self.embedding.weight.dtype, device=x.device)
        _clamp_embed_kernel[(256,)](
            x, self.embedding.weight, out, n,
            self.clamp_min, self.clamp_max, self.embedding_dim,
            BLOCK_N=32,
            BLOCK_DIM=triton.next_power_of_2(self.embedding_dim),
        )
        return out
