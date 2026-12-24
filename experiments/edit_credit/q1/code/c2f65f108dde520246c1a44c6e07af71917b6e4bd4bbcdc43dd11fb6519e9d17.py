import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_clamp_kernel(
    idx_ptr,          # *i64 index tensor, shape [N]
    weight_ptr,       # *f32 weight table, shape [num_embeddings, embedding_dim]
    out_ptr,          # *f32 output, shape [N, embedding_dim]
    N,                # number of rows (len of idx)
    embedding_dim,    # columns
    clamp_min,
    clamp_max,
    BLOCK_N: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    row0 = tl.program_id(0)
    dim_block = tl.program_id(1)

    # each program handles BLOCK_N rows starting at row0*BLOCK_N and a slice of dims
    rows = row0 * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = rows < N

    idx = tl.load(idx_ptr + rows, mask=row_mask, other=0)

    dim_start = dim_block * BLOCK_DIM
    dims = dim_start + tl.arange(0, BLOCK_DIM)
    dim_mask = dims < embedding_dim

    # gather: weight[idx, dim] -> address = idx*embedding_dim + dim
    base = idx[:, None] * embedding_dim + dims[None, :]
    mask2d = row_mask[:, None] & dim_mask[None, :]
    vals = tl.load(weight_ptr + base, mask=mask2d, other=0.0)

    vals = tl.maximum(tl.minimum(vals, clamp_max), clamp_min)

    out_base = rows[:, None] * embedding_dim + dims[None, :]
    tl.store(out_ptr + out_base, vals, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(
        self,
        embedding_dim,
        num_embeddings,
        padding_idx,
        max_norm,
        norm_type,
        scale_grad_by_freq,
        sparse,
        clamp_min,
        clamp_max,
    ):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings,
            embedding_dim,
            padding_idx=padding_idx,
            max_norm=max_norm,
            norm_type=norm_type,
            scale_grad_by_freq=scale_grad_by_freq,
            sparse=sparse,
        )
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings

    def forward(self, x):
        weight = self.embedding.weight
        N = x.shape[0]
        embedding_dim = self.embedding_dim
        out = torch.empty((N, embedding_dim), device=x.device, dtype=weight.dtype)

        BLOCK_N = 1
        BLOCK_DIM = triton.next_power_of_2(embedding_dim)
        # grid: (rows, dim_blocks). embedding_dim small so one dim block covers it.
        dim_blocks = triton.cdiv(embedding_dim, BLOCK_DIM)
        grid = (N, dim_blocks)
        _embedding_clamp_kernel[grid](
            x, weight, out,
            N, embedding_dim,
            self.clamp_min, self.clamp_max,
            BLOCK_N=BLOCK_N,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
