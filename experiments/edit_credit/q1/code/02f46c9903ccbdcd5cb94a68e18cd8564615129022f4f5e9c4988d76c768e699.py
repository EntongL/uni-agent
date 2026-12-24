import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embed_kernel(X, Table, Out, M, N, clamp_min, clamp_max, embedding_dim,
                        BLOCK_M: tl.constexpr, BLOCK_DIM: tl.constexpr):
    num_m = tl.cdiv(M, BLOCK_M)
    for m in range(tl.program_id(0), num_m, tl.num_programs(0)):
        row = m * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = row < M
        x = tl.load(X + row, mask=row_mask, other=0)
        x = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
        idx = tl.cast(x, tl.int32)
        d = tl.arange(0, BLOCK_DIM)
        d_mask = d < embedding_dim
        vals = tl.load(Table + idx * embedding_dim + d, mask=d_mask, other=0)
        tl.store(Out + row * embedding_dim + d, vals, mask=row_mask & d_mask)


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
        m, n = x.shape
        out = torch.empty((m, n, self.embedding_dim),
                          dtype=self.embedding.weight.dtype, device=x.device)
        _clamp_embed_kernel[(256,)](
            x, self.embedding.weight, out, m, n,
            self.clamp_min, self.clamp_max, self.embedding_dim,
            BLOCK_M=32,
            BLOCK_DIM=triton.next_power_of_2(self.embedding_dim),
        )
        return out
