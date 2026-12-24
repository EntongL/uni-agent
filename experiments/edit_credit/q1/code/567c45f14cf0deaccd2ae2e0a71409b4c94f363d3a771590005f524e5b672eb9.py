import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_embedding_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    emb_size,
    emb_dim,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    e = tl.program_id(1)

    idx = tl.load(x_ptr + row * emb_size + e)
    idx = tl.minimum(tl.maximum(idx, 0), 6)
    idx = idx.to(tl.int64)

    dim_offs = tl.arange(0, BLOCK_DIM)
    dim_mask = dim_offs < emb_dim
    vals = tl.load(weight_ptr + idx * emb_dim + dim_offs,
                   mask=dim_mask, other=0)
    tl.store(out_ptr + (row * emb_size + e) * emb_dim + dim_offs,
             vals, mask=dim_mask)


class ModelNew(nn.Module):
    def __init__(self, emb_size, emb_dim, num_embeddings):
        super().__init__()
        self.emb_size = emb_size
        self.emb_dim = emb_dim
        self.num_embeddings = num_embeddings
        self.embedding = nn.Embedding(num_embeddings, emb_dim)

    def forward(self, x):
        out = torch.empty(
            (x.shape[0], self.emb_size, self.emb_dim),
            dtype=self.embedding.weight.dtype,
            device=x.device,
        )
        grid = (x.shape[0], self.emb_size)
        _relu6_embedding_kernel[grid](
            x,
            self.embedding.weight,
            out,
            self.emb_size,
            self.emb_dim,
            BLOCK_DIM=triton.next_power_of_2(self.emb_dim),
        )
        return out
