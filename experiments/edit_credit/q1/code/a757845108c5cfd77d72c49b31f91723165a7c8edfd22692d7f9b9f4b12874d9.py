import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_clip_kernel(weight_ptr, idx_ptr, out_ptr,
                     num_rows, dim, max_norm,
                     TILE_ROWS: tl.constexpr, TILE_DIM: tl.constexpr):
    row0 = tl.program_id(0)
    for rb in tl.range(0, num_rows, TILE_ROWS):
        rows = row0 + rb + tl.arange(0, TILE_ROWS)
        cols = tl.arange(0, TILE_DIM)
        row_mask = rows < num_rows
        col_mask = cols < dim
        idx = tl.load(idx_ptr + rows, mask=row_mask, other=0)
        ptrs = weight_ptr + idx[:, None] * dim + cols[None, :]
        vals = tl.load(ptrs, mask=row_mask[:, None] & col_mask[None, :], other=0.0)
        vals = tl.minimum(vals, max_norm)
        optrs = out_ptr + rows[:, None] * dim + cols[None, :]
        tl.store(optrs, vals, mask=row_mask[:, None] & col_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.max_norm = max_norm
        self.weight = nn.Parameter(torch.randn(num_embeddings, embedding_dim))

    def forward(self, x):
        E = self.embedding_dim
        x = x.to(torch.long)
        N = x.numel()
        flat_idx = x.reshape(-1).contiguous()
        out = torch.empty((N, E), dtype=self.weight.dtype, device=self.weight.device)

        TILE_DIM = triton.next_power_of_2(E)
        if TILE_DIM <= 16:
            TILE_ROWS = 8
        elif TILE_DIM <= 64:
            TILE_ROWS = 4
        elif TILE_DIM <= 256:
            TILE_ROWS = 2
        else:
            TILE_ROWS = 1
        if N % TILE_ROWS == 0:
            rows_per_prog = N // TILE_ROWS
        else:
            rows_per_prog = (N + TILE_ROWS - 1) // TILE_ROWS
        grid = (triton.cdiv(rows_per_prog, TILE_ROWS),)
        _emb_clip_kernel[grid](
            self.weight, flat_idx, out, N, E, float(self.max_norm),
            TILE_ROWS=TILE_ROWS, TILE_DIM=TILE_DIM,
        )
        return out.view(x.shape + (E,))
