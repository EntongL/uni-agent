import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embedding_kernel(
    x_ptr, weight_ptr, out_ptr,
    clamp_min, clamp_max,
    embedding_dim, num_embeddings,
    x_numel,
    BLOCK_X: tl.constexpr, BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    x_block_start = pid * BLOCK_X
    x_off = x_block_start + tl.arange(0, BLOCK_X)
    x_mask = x_off < x_numel

    x = tl.load(x_ptr + x_off, mask=x_mask, other=0.0)
    x = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
    idx = x.to(tl.int32)
    idx = tl.minimum(tl.maximum(idx, 0), num_embeddings - 1)

    # gather embedding rows for this x block: shape (BLOCK_X, BLOCK_E)
    e_off = tl.arange(0, BLOCK_E)
    e_mask = e_off < embedding_dim
    rows = tl.load(weight_ptr + idx[:, None] * embedding_dim + e_off[None, :],
                   mask=e_mask[None, :], other=0.0)

    out_off = x_off[:, None] * embedding_dim + e_off[None, :]
    out_mask = x_mask[:, None] & e_mask[None, :]
    tl.store(out_ptr + out_off, rows, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        out = torch.empty(
            (x.shape[0], x.shape[1], self.embedding_dim),
            device=x.device, dtype=self.embedding.weight.dtype,
        )
        x_numel = x.numel()
        BLOCK_X = 128
        BLOCK_E = 64
        grid = ((x_numel + BLOCK_X - 1) // BLOCK_X,)
        _clamp_embedding_kernel[grid](
            x, self.embedding.weight, out,
            self.clamp_min, self.clamp_max,
            self.embedding_dim, self.num_embeddings,
            x_numel,
            BLOCK_X=BLOCK_X, BLOCK_E=BLOCK_E,
        )
        return out
