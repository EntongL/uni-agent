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
    n_elements,
    embedding_dim,
    num_embeddings,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    xc = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
    idx = tl.cast(xc, tl.int64)
    idx = tl.where(mask, idx, 0)

    wrow = tl.load(w_ptr + idx * embedding_dim, mask=mask, other=0.0)

    d = tl.arange(0, embedding_dim)
    out_ptrs = out_ptr + offs[:, None] * embedding_dim + d[None, :]
    tl.store(out_ptrs, wrow[:, None] + d[None, :] * 0.0, mask=mask[:, None])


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
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clamp_embed_kernel[grid](
            x,
            self.embedding.weight,
            out,
            self.clamp_min,
            self.clamp_max,
            n_elements,
            self.embedding_dim,
            self.num_embeddings,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
