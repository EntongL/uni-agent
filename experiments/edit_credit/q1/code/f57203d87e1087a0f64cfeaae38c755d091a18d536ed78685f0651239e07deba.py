import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    weight_ptr, indices_ptr, out_ptr,
    embedding_dim, seq_len,
    BLOCK_DIM: tl.constexpr, BLOCK_SEQ: tl.constexpr,
):
    row = tl.program_id(0)
    dim_off = tl.arange(0, BLOCK_DIM)
    seq_off = tl.arange(0, BLOCK_SEQ)
    # gather index for this output row (row maps to a seq position)
    idx = tl.load(indices_ptr + row)
    # load embedding vector for that index
    vec = tl.load(weight_ptr + idx * embedding_dim + dim_off)
    out_val = tl.abs(vec)
    tl.store(out_ptr + row * embedding_dim + dim_off, out_val)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self._embedding_dim = embedding_dim

    def forward(self, x):
        x = x.reshape(-1)
        seq_len = x.shape[0]
        embedding_dim = self._embedding_dim
        out = torch.empty((seq_len, embedding_dim), device=x.device, dtype=torch.float32)
        grid = (seq_len,)
        _embedding_abs_kernel[grid](
            self.embedding.weight, x, out,
            embedding_dim, seq_len,
            BLOCK_DIM=_next_pow2(embedding_dim),
            BLOCK_SEQ=1,
        )
        return out
