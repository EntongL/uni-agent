import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_embedding_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    batch_size,
    emb_size,
    emb_dim,
    BLOCK_DIM: tl.constexpr,
):
    total = batch_size * emb_size
    dim_offs = tl.arange(0, BLOCK_DIM)
    dim_mask = dim_offs < emb_dim

    for start in range(0, total, tl.num_programs(0)):
        flat = start + tl.program_id(0)
        row = flat // emb_size
        e = flat % emb_size

        idx = tl.load(x_ptr + flat)
        idx = tl.minimum(tl.maximum(idx, 0), 6)
        idx = idx.to(tl.int64)

        vals = tl.load(weight_ptr + idx * emb_dim + dim_offs,
                       mask=dim_mask, other=0)
        tl.store(out_ptr + flat * emb_dim + dim_offs, vals, mask=dim_mask)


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
        grid = (256,)
        _relu6_embedding_kernel[grid](
            x,
            self.embedding.weight,
            out,
            x.shape[0],
            self.emb_size,
            self.emb_dim,
            BLOCK_DIM=triton.next_power_of_2(self.emb_dim),
        )
        return out
