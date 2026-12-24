import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    idx_ptr,
    w_ptr,
    out_ptr,
    seq_len,
    dim,
    BLOCK_IDX: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    idx_offs = tl.arange(0, BLOCK_IDX)
    idx_mask = idx_offs < seq_len
    idx = tl.load(idx_ptr + idx_offs, mask=idx_mask, other=0)

    dim_offs = tl.arange(0, BLOCK_DIM)
    dim_mask = dim_offs < dim

    # gather weights: [BLOCK_IDX, BLOCK_DIM]
    row_ptr = w_ptr + idx[:, None] * dim
    w = tl.load(row_ptr + dim_offs[None, :], mask=idx_mask[:, None] & dim_mask[None, :], other=0.0)

    res = w > 0.5

    out_offs = idx_offs[:, None] * dim + dim_offs[None, :]
    tl.store(out_ptr + out_offs, res, mask=idx_mask[:, None] & dim_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        seq_len = shape[0]
        dim = self.embedding.embedding_dim

        idx = x.reshape(-1).contiguous()
        w = self.embedding.weight  # [num_embeddings, dim]
        out = torch.empty((seq_len, dim), dtype=torch.bool, device=x.device)

        BLOCK_IDX = 32
        BLOCK_DIM = 128
        if dim > BLOCK_DIM:
            BLOCK_DIM = triton.next_power_of_2(dim)
        if seq_len > BLOCK_IDX:
            BLOCK_IDX = triton.next_power_of_2(seq_len)

        _embedding_gt_kernel[(1,)](
            idx,
            w,
            out,
            seq_len,
            dim,
            BLOCK_IDX=BLOCK_IDX,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
