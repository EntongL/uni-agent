import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_rsqrt_sum_kernel(
    indices,
    weights,
    out,
    num_rows,
    embedding_dim,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    idx = tl.load(indices + row)
    offs = tl.arange(0, BLOCK_DIM)
    ptr = weights + idx * embedding_dim + offs
    x = tl.load(ptr)
    ss = tl.sum(x * x)
    scale = tl.rsqrt(ss + 1e-9)
    tl.store(out + row * embedding_dim + offs, x * scale)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        self.weight.data.normal_(mean=0.0, std=0.02)

    def forward(self, x):
        out = torch.empty(
            x.shape[0], self.embedding_dim, device=x.device, dtype=self.weight.dtype
        )
        BLOCK_DIM = triton.next_power_of_2(self.embedding_dim)
        _embed_rsqrt_sum_kernel[(x.shape[0],)](
            x,
            self.weight,
            out,
            x.shape[0],
            self.embedding_dim,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
