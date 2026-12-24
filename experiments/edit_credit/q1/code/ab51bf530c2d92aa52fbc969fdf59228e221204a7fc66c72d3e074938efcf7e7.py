import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    idx_ptr,
    w_ptr,
    out_ptr,
    dim,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)

    idx = tl.load(idx_ptr + row)

    dim_offs = col * BLOCK_DIM + tl.arange(0, BLOCK_DIM)
    dim_mask = dim_offs < dim

    w = tl.load(w_ptr + idx * dim + dim_offs, mask=dim_mask, other=0.0)
    res = w > 0.5

    tl.store(out_ptr + row * dim + dim_offs, res, mask=dim_mask)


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

        BLOCK_DIM = 128
        if dim > BLOCK_DIM:
            BLOCK_DIM = triton.next_power_of_2(dim)
        num_dim_blocks = triton.cdiv(dim, BLOCK_DIM)

        _embedding_gt_kernel[(seq_len, num_dim_blocks)](
            idx,
            w,
            out,
            dim,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
