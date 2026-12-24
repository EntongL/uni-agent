import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embedding_kernel(
    x_ptr, emb_ptr, out_ptr,
    clamp_min, clamp_max,
    total_elements, embedding_dim,
    BLOCK_X: tl.constexpr, BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    x_off = pid * BLOCK_X + tl.arange(0, BLOCK_X)
    x_mask = x_off < total_elements

    vals = tl.load(x_ptr + x_off, mask=x_mask, other=0)
    vals = tl.minimum(tl.maximum(vals, clamp_min), clamp_max)
    idx = vals.to(tl.int32)

    e_off = tl.arange(0, BLOCK_E)
    e_mask = e_off < embedding_dim

    # gather: out[x_off, e_off] = emb[idx[x_off], e_off]
    emb_vals = tl.load(emb_ptr + idx[:, None] * embedding_dim + e_off[None, :],
                       mask=x_mask[:, None] & e_mask[None, :], other=0)
    tl.store(out_ptr + x_off[:, None] * embedding_dim + e_off[None, :],
             emb_vals, mask=x_mask[:, None] & e_mask[None, :])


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
        total = x.shape[0] * x.shape[1]
        BLOCK_X = 64
        BLOCK_E = 64
        grid = ((total + BLOCK_X - 1) // BLOCK_X,)
        _clamp_embedding_kernel[grid](
            x, self.embedding.weight, out,
            self.clamp_min, self.clamp_max,
            total, self.embedding_dim,
            BLOCK_X=BLOCK_X, BLOCK_E=BLOCK_E,
        )
        return out
