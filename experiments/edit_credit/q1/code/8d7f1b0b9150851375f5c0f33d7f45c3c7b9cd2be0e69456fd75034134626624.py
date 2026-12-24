import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_ceil_clamp_kernel(
    weight_ptr,
    indices_ptr,
    out_ptr,
    embedding_dim,
    max_val,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(indices_ptr + row)
    cols = tl.arange(0, BLOCK_DIM)
    mask = cols < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + cols, mask=mask, other=0.0)
    vals = tl.ceil(vals)
    vals = tl.minimum(vals, max_val)
    tl.store(out_ptr + row * embedding_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_val):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.max_val = max_val
        self.embedding_dim = embedding_dim

    def forward(self, x):
        out = torch.empty((x.shape[0], self.embedding_dim),
                          device=x.device, dtype=self.embedding.weight.dtype)
        BLOCK_DIM = 128
        grid = (x.shape[0],)
        _embedding_ceil_clamp_kernel[grid](
            self.embedding.weight,
            x,
            out,
            self.embedding_dim,
            self.max_val,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
