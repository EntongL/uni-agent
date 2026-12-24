import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embed_kernel(
    x_ptr, weight_ptr, out_ptr,
    clamp_min, clamp_max,
    num_rows, embedding_dim,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    cols = col * BLOCK + tl.arange(0, BLOCK)
    col_mask = cols < embedding_dim
    xv = tl.load(x_ptr + row)
    idx = tl.minimum(tl.maximum(xv, clamp_min), clamp_max).to(tl.int32)
    w = tl.load(weight_ptr + idx * embedding_dim + cols, mask=col_mask, other=0.0)
    tl.store(out_ptr + row * embedding_dim + cols, w, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        out = torch.empty((x.shape[0], self.embedding_dim),
                          device=x.device, dtype=self.embedding.weight.dtype)
        block = 128
        cols_blocks = (self.embedding_dim + block - 1) // block
        grid = (x.shape[0], cols_blocks)
        _clamp_embed_kernel[grid](
            x, self.embedding.weight, out,
            self.clamp_min, self.clamp_max,
            x.shape[0], self.embedding_dim,
            BLOCK=block,
        )
        return out
