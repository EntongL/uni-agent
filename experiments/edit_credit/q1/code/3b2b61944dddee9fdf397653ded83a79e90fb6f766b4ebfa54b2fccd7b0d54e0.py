import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_pad_kernel(
    weight_ptr,
    indices_ptr,
    out_ptr,
    seq_len,
    embedding_dim,
    pad_left,
    pad_right,
    pad_value,
    BLOCK_SEQ: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    # Each program handles a tile of (sequence, embedding_dim)
    seq_start = tl.program_id(0) * BLOCK_SEQ
    dim_start = tl.program_id(1) * BLOCK_DIM

    seq_off = seq_start + tl.arange(0, BLOCK_SEQ)
    dim_off = dim_start + tl.arange(0, BLOCK_DIM)

    seq_mask = seq_off < seq_len
    dim_mask = dim_off < embedding_dim

    # Gather token ids for this sequence tile
    token_ids = tl.load(indices_ptr + seq_off, mask=seq_mask, other=0)

    # Load embedding rows: [BLOCK_SEQ, BLOCK_DIM]
    emb = tl.load(
        weight_ptr + token_ids[:, None] * embedding_dim + dim_off[None, :],
        mask=seq_mask[:, None] & dim_mask[None, :],
        other=0.0,
    )

    # Output sequence length = seq_len + pad_left + pad_right
    out_seq_len = seq_len + pad_left + pad_right
    out_seq_off = tl.program_id(0) * BLOCK_SEQ + tl.arange(0, BLOCK_SEQ)
    out_seq_mask = out_seq_off < out_seq_len

    # Map output position back to input position
    in_pos = out_seq_off - pad_left
    in_mask = out_seq_mask & (in_pos >= 0) & (in_pos < seq_len)

    # Gather from emb where in range, else pad_value
    # We need to index emb by (in_pos - seq_start)
    local_in = in_pos - seq_start
    local_mask = in_mask & (local_in >= 0) & (local_in < BLOCK_SEQ)
    gathered = tl.load(
        weight_ptr + tl.load(indices_ptr + in_pos, mask=in_mask, other=0)[:, None] * embedding_dim + dim_off[None, :],
        mask=in_mask[:, None] & dim_mask[None, :],
        other=0.0,
    )
    result = tl.where(in_mask[:, None] & dim_mask[None, :], gathered, pad_value)

    tl.store(
        out_ptr + out_seq_off[:, None] * embedding_dim + dim_off[None, :],
        result,
        mask=out_seq_mask[:, None] & dim_mask[None, :],
    )


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_size, padding_value):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_size = padding_size
        self.padding_value = padding_value
        self.weight = torch.randn(num_embeddings, embedding_dim) * 0.02

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[0]
        pad_left, pad_right = self.padding_size
        out_seq_len = seq_len + pad_left + pad_right
        out = torch.empty(
            (out_seq_len, self.embedding_dim),
            dtype=self.weight.dtype,
            device=self.weight.device,
        )
        BLOCK_SEQ = 16
        BLOCK_DIM = 16
        grid = (
            (out_seq_len + BLOCK_SEQ - 1) // BLOCK_SEQ,
            (self.embedding_dim + BLOCK_DIM - 1) // BLOCK_DIM,
        )
        _embedding_pad_kernel[grid](
            self.weight,
            x,
            out,
            seq_len,
            self.embedding_dim,
            pad_left,
            pad_right,
            self.padding_value,
            BLOCK_SEQ=BLOCK_SEQ,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
