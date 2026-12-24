import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_gt_kernel(
    emb_ptr, idx_ptr, out_ptr,
    embedding_dim, total,
    BLOCK_DIM: tl.constexpr, BLOCK_ROW: tl.constexpr,
):
    pid = tl.program_id(0)
    row0 = pid * BLOCK_ROW
    offs_row = row0 + tl.arange(0, BLOCK_ROW)
    row_mask = offs_row < total

    idx = tl.load(idx_ptr + offs_row, mask=row_mask, other=0)
    base = idx.to(tl.int64) * embedding_dim

    offs_d = tl.arange(0, BLOCK_DIM)
    d_mask = offs_d < embedding_dim
    mask = row_mask[:, None] & d_mask[None, :]

    vals = tl.load(emb_ptr + base[:, None] + offs_d[None, :], mask=mask, other=0.0)
    out = vals > 0.5
    tl.store(out_ptr + offs_row[:, None] * embedding_dim + offs_d[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        # Same embedding table as the reference nn.Embedding.
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, dtype=torch.float32)
        )
        self.weight.data = nn.init._no_grad_trunc_normal_(
            self.weight.data, mean=0.0, std=0.02, a=-2, b=2
        )
        if padding_idx is not None:
            self.weight.data[padding_idx].zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        total = shape.numel()
        x_flat = x.reshape(-1)
        out = torch.empty(total, self.embedding_dim, dtype=torch.bool, device=x.device)

        embedding_dim = self.embedding_dim
        BLOCK_DIM = triton.next_power_of_2(embedding_dim)
        BLOCK_ROW = 16

        grid = (triton.cdiv(total, BLOCK_ROW),)
        _embedding_gt_kernel[grid](
            self.weight, x_flat, out,
            embedding_dim, total,
            BLOCK_DIM=BLOCK_DIM, BLOCK_ROW=BLOCK_ROW,
        )
        return out.reshape(shape[0], shape[1], embedding_dim)
