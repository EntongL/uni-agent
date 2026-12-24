import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_clamp_kernel(
    weight_ptr,
    indices_ptr,
    out_ptr,
    embedding_dim,
    max_norm,
    num_rows,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    idx = tl.load(indices_ptr + row)
    cols = tl.arange(0, BLOCK_DIM)
    mask = cols < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + cols, mask=mask, other=0.0)
    result = tl.minimum(vals, max_norm)
    tl.store(out_ptr + row * embedding_dim + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.max_norm = max_norm
        self.embedding_dim = embedding_dim

    def forward(self, x):
        out = torch.empty((x.shape[0], self.embedding_dim),
                          device=x.device, dtype=self.embedding.weight.dtype)
        num_rows = x.shape[0]
        block_dim = triton.next_power_of_2(self.embedding_dim)
        _embedding_clamp_kernel[(num_rows,)](
            self.embedding.weight,
            x,
            out,
            self.embedding_dim,
            self.max_norm,
            num_rows,
            BLOCK_DIM=block_dim,
        )
        return out
