import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_expm1_kernel(
    indices_ptr,
    weight_ptr,
    out_ptr,
    seq_len,
    embedding_dim,
    BLOCK_SEQ: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    row_off = pid * BLOCK_SEQ + tl.arange(0, BLOCK_SEQ)
    row_mask = row_off < seq_len
    idx = tl.load(indices_ptr + row_off, mask=row_mask, other=0)
    dim_off = tl.arange(0, BLOCK_DIM)
    dim_mask = dim_off < embedding_dim
    # gather rows: [BLOCK_SEQ, BLOCK_DIM]
    row_ptr = weight_ptr + idx[:, None] * embedding_dim + dim_off[None, :]
    mask = row_mask[:, None] & dim_mask[None, :]
    vals = tl.load(row_ptr, mask=mask, other=0.0)
    result = tl.exp(vals) - 1.0
    out_offset = row_off[:, None] * embedding_dim + dim_off[None, :]
    tl.store(out_ptr + out_offset, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        # Use nn.Embedding so weight initialization matches the reference exactly.
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[0]
        weight = self.embedding.weight
        out = torch.empty((seq_len, self.embedding_dim), dtype=weight.dtype, device=x.device)
        BLOCK_SEQ = 16
        BLOCK_DIM = 16
        grid = (triton.cdiv(seq_len, BLOCK_SEQ),)
        _embedding_expm1_kernel[grid](
            x,
            weight,
            out,
            seq_len,
            self.embedding_dim,
            BLOCK_SEQ=BLOCK_SEQ,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
