import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_rsqrt_sum_kernel(
    idx,
    embedding,
    out,
    num_rows,
    embedding_dim,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    if row < num_rows:
        i = tl.load(idx + row)
        offs = tl.arange(0, BLOCK_DIM)
        vec = tl.load(embedding + i * embedding_dim + offs)
        ss = tl.sum(vec * vec)
        scale = tl.rsqrt(ss + 1e-9)
        tl.store(out + row * embedding_dim + offs, vec * scale)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x_flat = x.reshape(-1)
        num_rows = x_flat.numel()
        out = torch.empty(
            num_rows,
            self.embedding_dim,
            device=x.device,
            dtype=self.embedding.weight.dtype,
        )
        _embedding_rsqrt_sum_kernel[(num_rows,)](
            x_flat,
            self.embedding.weight,
            out,
            num_rows,
            self.embedding_dim,
            BLOCK_DIM=self.embedding_dim,
        )
        return out
