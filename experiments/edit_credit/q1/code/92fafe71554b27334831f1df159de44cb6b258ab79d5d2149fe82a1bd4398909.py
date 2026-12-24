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
    num_embeddings,
    BLOCK_EMB: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    emb_offs = tl.arange(0, BLOCK_EMB)
    dim_offs = tl.arange(0, BLOCK_DIM)
    emb_mask = emb_offs < emb_size

    idx = tl.load(x_ptr + row * emb_size + emb_offs, mask=emb_mask, other=0)
    idx = tl.minimum(tl.maximum(idx, 0), 6)
    idx = idx.to(tl.int64)

    # gather rows from weight: weight[idx, :]
    rows = tl.load(weight_ptr + idx * emb_dim + dim_offs[None, :],
                   mask=emb_mask[:, None], other=0)
    tl.store(out_ptr + row * emb_size * emb_dim
             + emb_offs[:, None] * emb_dim + dim_offs[None, :],
             rows, mask=emb_mask[:, None])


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
        grid = (x.shape[0],)
        _relu6_embedding_kernel[grid](
            x,
            self.embedding.weight,
            out,
            self.emb_size,
            self.emb_dim,
            self.num_embeddings,
            BLOCK_EMB=triton.next_power_of_2(self.emb_size),
            BLOCK_DIM=triton.next_power_of_2(self.emb_dim),
        )
        return out
