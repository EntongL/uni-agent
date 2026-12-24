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
    seq_off = pid * BLOCK_SEQ
    seq_mask = seq_off < seq_len
    idx = tl.load(indices_ptr + seq_off, mask=seq_mask, other=0)
    dim_off = tl.arange(0, BLOCK_DIM)
    dim_mask = dim_off < embedding_dim
    # gather rows: [BLOCK_SEQ, BLOCK_DIM]
    row_ptr = weight_ptr + idx[:, None] * embedding_dim + dim_off[None, :]
    mask = seq_mask[:, None] & dim_mask[None, :]
    vals = tl.load(row_ptr, mask=mask, other=0.0)
    result = tl.exp(vals) - 1.0
    out_ptr = out_ptr + seq_off * embedding_dim
    tl.store(out_ptr + dim_off[None, :], result, mask=mask)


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
