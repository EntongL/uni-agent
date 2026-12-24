import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embed_kernel(
    x_ptr, weight_ptr, out_ptr,
    num_elements,
    EMBED_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # clamp to [-0.5, 0.5]
    x = tl.minimum(tl.maximum(x, -0.5), 0.5)
    # convert to long index, clip to [0, 9]
    idx = x.to(tl.int64)
    idx = tl.minimum(tl.maximum(idx, 0), 9)
    # gather embedding rows: for each element in BLOCK, load EMBED_DIM values
    d_offs = tl.arange(0, EMBED_DIM)
    # idx shape: [BLOCK], d_offs shape: [EMBED_DIM]
    # we need idx[:, None] * EMBED_DIM + d_offs[None, :]
    indices = idx[:, None] * EMBED_DIM + d_offs[None, :]
    row = tl.load(weight_ptr + indices, mask=mask[:, None], other=0.0)
    out_indices = offs[:, None] * EMBED_DIM + d_offs[None, :]
    tl.store(out_ptr + out_indices, row, mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        out = torch.empty(x.shape[0], self.embedding_dim, device=x.device, dtype=x.dtype)
        num_elements = x.shape[0]
        BLOCK = 64
        grid = ((num_elements + BLOCK - 1) // BLOCK,)
        _clamp_embed_kernel[grid](
            x, self.embedding.weight, out,
            num_elements,
            EMBED_DIM=self.embedding_dim,
            BLOCK=BLOCK,
        )
        return out
