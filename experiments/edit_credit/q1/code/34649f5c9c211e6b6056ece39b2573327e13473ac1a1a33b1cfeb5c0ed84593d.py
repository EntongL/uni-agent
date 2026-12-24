import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_min_kernel(
    weight_ptr, indices_ptr, out_ptr,
    embedding_dim, max_norm,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(indices_ptr + row).to(tl.int32)
    cols = tl.arange(0, BLOCK_DIM)
    mask = cols < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + cols, mask=mask, other=0)
    result = tl.minimum(vals, max_norm)
    tl.store(out_ptr + row * embedding_dim + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.max_norm = max_norm
        self.embedding_dim = embedding_dim

    def forward(self, x):
        w = self.embedding.weight
        out = torch.empty(x.shape[0], self.embedding_dim, device=x.device, dtype=w.dtype)
        BLOCK_DIM = 8
        _embedding_min_kernel[(x.shape[0],)](
            w, x, out, self.embedding_dim, self.max_norm,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
