import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embed_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    clamp_min,
    clamp_max,
    n_rows,
    embedding_dim,
    num_embeddings,
    BLOCK_SIZE: tl.constexpr,
):
    # Total number of output elements = n_rows * embedding_dim.
    # Each program handles a tile of the flattened (row, dim) output grid,
    # loading the per-row clamped index (1D, stride-1) and the per-element
    # weight offset (1D, runtime stride) -- no 2D broadcast of a strided load.
    total = n_rows * embedding_dim
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    row = offs // embedding_dim
    d = offs % embedding_dim

    x = tl.load(x_ptr + row, mask=mask, other=0.0)
    xc = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
    idx = tl.cast(xc, tl.int64)
    idx = tl.where(mask, idx, 0)

    val = tl.load(w_ptr + idx * embedding_dim + d, mask=mask, other=0.0)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        out = torch.empty(x.shape + (self.embedding_dim,),
                          dtype=self.embedding.weight.dtype,
                          device=x.device)
        n_rows = x.numel()
        BLOCK_SIZE = 256
        total = n_rows * self.embedding_dim
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _clamp_embed_kernel[grid](
            x,
            self.embedding.weight,
            out,
            self.clamp_min,
            self.clamp_max,
            n_rows,
            self.embedding_dim,
            self.num_embeddings,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
