import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    table_ptr, idx_ptr, out_ptr,
    idx_len, emb_dim,
    BLOCK_IDX: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    idx_offsets = pid * BLOCK_IDX + tl.arange(0, BLOCK_IDX)
    idx_mask = idx_offsets < idx_len
    idx = tl.load(idx_ptr + idx_offsets, mask=idx_mask, other=0)
    dim_offsets = tl.arange(0, BLOCK_DIM)
    dim_mask = dim_offsets < emb_dim
    rows = table_ptr + idx[:, None] * emb_dim
    vals = tl.load(rows + dim_offsets[None, :],
                   mask=dim_mask[None, :], other=0.0)
    tl.store(out_ptr + idx_offsets[:, None] * emb_dim + dim_offsets[None, :],
             tl.abs(vals), mask=dim_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.numel(), self.embedding_dim),
                          device=x.device, dtype=torch.float32)
        table = self.embedding.weight
        idx_len = x.numel()
        BLOCK_IDX = max(1, idx_len)
        BLOCK_DIM = triton.next_power_of_2(self.embedding_dim)
        grid = (1,)
        _embedding_abs_kernel[grid](
            table, x, out, idx_len, self.embedding_dim,
            BLOCK_IDX=BLOCK_IDX, BLOCK_DIM=BLOCK_DIM,
        )
        return out
