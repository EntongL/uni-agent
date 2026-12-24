import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_embedding_kernel(
    x_ptr, weights_ptr, out_ptr,
    clamp_min, clamp_max, embedding_dim, numel, num_embeddings,
    BLOCK_R: tl.constexpr, BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    rows_per_prog = (numel + tl.num_programs(0) - 1) // tl.num_programs(0)
    row_start = pid * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, numel)
    row_off = row_start + tl.arange(0, BLOCK_R)
    row_mask = row_off < row_end
    x = tl.load(x_ptr + row_off, mask=row_mask, other=0)
    xc = tl.minimum(tl.maximum(x, clamp_min), clamp_max)
    idx = xc.to(tl.int64)
    idx = tl.minimum(tl.maximum(idx, 0), num_embeddings - 1)
    idx_col = tl.reshape(idx, (BLOCK_R, 1))
    row_mask_2d = tl.reshape(row_mask, (BLOCK_R, 1))
    e_off = tl.arange(0, BLOCK_E)
    e_row = tl.reshape(e_off, (1, BLOCK_E))
    vals = tl.load(weights_ptr + idx_col * embedding_dim + e_row, mask=row_mask_2d, other=0)
    out_off = tl.reshape(row_off, (BLOCK_R, 1)) * embedding_dim + e_row
    tl.store(out_ptr + out_off, vals, mask=row_mask_2d)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, num_embeddings, embedding_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        out_shape = tuple(x.shape) + (self.embedding_dim,)
        out = torch.empty(out_shape, dtype=self.embedding.weight.dtype, device=x.device)
        numel = x.numel()
        grid = (64,)
        _clamp_embedding_kernel[grid](
            x, self.embedding.weight, out,
            self.clamp_min, self.clamp_max, self.embedding_dim, numel, self.num_embeddings,
            BLOCK_R=128, BLOCK_E=50,
        )
        return out
