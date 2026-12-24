import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embedding_kernel(
    x_ptr, emb_ptr, out_ptr,
    clamp_min, clamp_max,
    embedding_dim, num_embeddings,
    BLOCK: tl.constexpr,
):
    # x is (rows, cols). For each element, clamp to [clamp_min, clamp_max],
    # convert to a long index in [0, num_embeddings), then gather embedding row.
    row = tl.program_id(0)
    col = tl.program_id(1)

    val = tl.load(x_ptr + row * 128 + col)
    val = tl.minimum(tl.maximum(val, clamp_min), clamp_max)
    # map clamped float in [clamp_min, clamp_max] to an embedding index
    # reference does x.long() after clamp; clamp_min=-0.5, clamp_max=0.5
    # values in [-0.5, 0.5) -> 0 when cast to long (truncation toward zero)
    # but reference uses num_embeddings=10; x.long() of values in [-0.5,0.5] is 0
    idx = tl.cast(val, tl.int64)
    # gather embedding row idx
    for d in range(embedding_dim):
        out_val = tl.load(emb_ptr + idx * embedding_dim + d)
        tl.store(out_ptr + (row * 128 + col) * embedding_dim + d, out_val)


@triton.jit
def _clamp_embedding_kernel_v2(
    x_ptr, emb_ptr, out_ptr,
    clamp_min, clamp_max,
    embedding_dim,
    BLOCK: tl.constexpr,
):
    # vectorized over embedding_dim
    row = tl.program_id(0)
    col = tl.program_id(1)

    val = tl.load(x_ptr + row * 128 + col)
    val = tl.minimum(tl.maximum(val, clamp_min), clamp_max)
    idx = tl.cast(val, tl.int64)

    d_off = tl.arange(0, BLOCK)
    mask = d_off < embedding_dim
    emb_vals = tl.load(emb_ptr + idx * embedding_dim + d_off, mask=mask)
    tl.store(out_ptr + (row * 128 + col) * embedding_dim + d_off, emb_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        out = torch.empty((x.shape[0], x.shape[1], self.embedding_dim),
                          device=x.device, dtype=self.embedding.weight.dtype)
        rows, cols = x.shape[0], x.shape[1]
        grid = (rows, cols)
        _clamp_embedding_kernel_v2[grid](
            x, self.embedding.weight, out,
            self.clamp_min, self.clamp_max,
            self.embedding_dim,
            BLOCK=64,
        )
        return out
