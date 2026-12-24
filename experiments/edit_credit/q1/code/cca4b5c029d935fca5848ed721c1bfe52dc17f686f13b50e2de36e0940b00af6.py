import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_bmm_kernel(
    weight_ptr,
    idx_ptr,
    out_ptr,
    batch,
    seq,
    dim,
    BLOCK_SEQ: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    b = tl.program_id(0)
    # gather the sequence embeddings for this batch: [BLOCK_SEQ, dim]
    seq_off = tl.arange(0, BLOCK_SEQ)
    seq_mask = seq_off < seq
    idx = tl.load(idx_ptr + b * seq + seq_off, mask=seq_mask, other=0)
    dim_off = tl.arange(0, BLOCK_DIM)
    dim_mask = dim_off < dim
    emb = tl.load(
        weight_ptr + idx[:, None] * dim + dim_off[None, :],
        mask=seq_mask[:, None] & dim_mask[None, :],
        other=0.0,
    )
    # out[b] = emb @ emb^T  -> [BLOCK_SEQ, BLOCK_DIM]
    result = tl.dot(emb, tl.trans(emb))
    tl.store(
        out_ptr + b * seq * dim + seq_off[:, None] * dim + dim_off[None, :],
        result,
        mask=seq_mask[:, None] & dim_mask[None, :],
    )


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        out = torch.empty(
            (x.shape[0], x.shape[1], self.embedding_dim),
            dtype=weight.dtype,
            device=weight.device,
        )
        batch, seq = x.shape
        dim = self.embedding_dim
        BLOCK_SEQ = max(16, triton.next_power_of_2(seq))
        BLOCK_DIM = max(16, triton.next_power_of_2(dim))
        grid = (batch,)
        _embedding_bmm_kernel[grid](
            weight,
            x,
            out,
            batch,
            seq,
            dim,
            BLOCK_SEQ=BLOCK_SEQ,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
