import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_gather_kernel(
    x_ptr, w_ptr, out_ptr,
    clamp_min, clamp_max,
    num_embeddings, embedding_dim,
    total,
    BLOCK: tl.constexpr,
    DIM_BLOCK: tl.constexpr,
):
    # 2D tiling: each program handles a tile of (row, dim) output positions.
    # Clamp x, truncate to an embedding index (torch x.long() truncates toward
    # zero), then gather the embedding_dim-wide rows from the shared weight.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    row = offs // embedding_dim
    dim = offs % embedding_dim
    mask = offs < total

    # Clamp then truncate toward zero, exactly like torch.clamp(...).long().
    x = tl.load(x_ptr + row, mask=mask, other=0.0)
    xc = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
    idx = xc.to(tl.int32)
    idx = tl.minimum(tl.maximum(idx, 0), num_embeddings - 1)

    col = tl.arange(0, DIM_BLOCK)
    cmask = col < embedding_dim
    wval = tl.load(w_ptr + idx * embedding_dim + col, mask=cmask, other=0.0)
    # Broadcast the gathered row across the dim tile, keep the right columns.
    out = tl.where((dim[:, None] == col[None, :]) & mask[:, None], wval[None, :], 0.0)
    tl.store(out_ptr + offs[:, None] * embedding_dim + col[None, :], out, mask=cmask[None, :])


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        # Shared with the reference model's nn.Embedding so the gather reads
        # the same weights the reference was initialized with.
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        w = self.embedding.weight
        out = torch.empty(x.shape + (self.embedding_dim,), dtype=torch.float32, device=x.device)
        total = x.numel()
        if total == 0:
            return out
        dim_block = triton.next_power_of_2(self.embedding_dim)
        block = triton.next_power_of_2(self.embedding_dim)
        grid = (triton.cdiv(total, block),)
        _clamp_gather_kernel[grid](
            x, w, out,
            self.clamp_min, self.clamp_max,
            self.num_embeddings, self.embedding_dim,
            total,
            BLOCK=block,
            DIM_BLOCK=dim_block,
        )
        return out
