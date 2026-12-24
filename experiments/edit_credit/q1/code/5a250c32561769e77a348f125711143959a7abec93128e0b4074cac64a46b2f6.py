import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_pad_kernel(
    token_ids, embedding, out,
    seq_len, embedding_dim,
    pad_left, pad_right, padding_value,
    BLOCK_SEQ: tl.constexpr, BLOCK_DIM: tl.constexpr,
):
    # Each program handles a tile of the output sequence dimension.
    # Output shape: (seq_len + pad_left + pad_right, embedding_dim)
    out_seq = seq_len + pad_left + pad_right
    pid = tl.program_id(0)
    seq_start = pid * BLOCK_SEQ
    seq_end = tl.minimum(seq_start + BLOCK_SEQ, out_seq)

    for s in range(seq_start, seq_end):
        # Determine if this output position is padding or a real token
        # Real tokens occupy output positions [pad_left, pad_left + seq_len)
        token_pos = s - pad_left
        is_valid = (token_pos >= 0) & (token_pos < seq_len)
        # Load token id (clamp to 0 for invalid positions to avoid OOB)
        safe_token_pos = tl.where(is_valid, token_pos, 0)
        token_id = tl.load(token_ids + safe_token_pos)
        # Load embedding row: embedding[token_id, :]
        dim_offsets = tl.arange(0, BLOCK_DIM)
        dim_mask = dim_offsets < embedding_dim
        emb_row = tl.load(embedding + token_id * embedding_dim + dim_offsets,
                          mask=dim_mask, other=0.0)
        # Select padding value or embedding
        result = tl.where(is_valid, emb_row, padding_value)
        # Store to output
        tl.store(out + s * embedding_dim + dim_offsets, result, mask=dim_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_size, padding_value):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_size = padding_size
        self.padding_value = padding_value
        # Create the embedding parameter (matches reference nn.Embedding)
        self.embedding_weight = torch.randn(num_embeddings, embedding_dim) * 0.02

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[0]
        pad_left, pad_right = self.padding_size
        out_seq = seq_len + pad_left + pad_right
        embedding_dim = self.embedding_dim

        out = torch.empty((out_seq, embedding_dim), dtype=self.embedding_weight.dtype,
                          device=self.embedding_weight.device)

        # Choose block sizes
        BLOCK_DIM = 16
        while BLOCK_DIM < embedding_dim:
            BLOCK_DIM *= 2
        BLOCK_SEQ = 1

        grid = (out_seq,)
        _embedding_pad_kernel[grid](
            x, self.embedding_weight, out,
            seq_len, embedding_dim,
            pad_left, pad_right, self.padding_value,
            BLOCK_SEQ=BLOCK_SEQ, BLOCK_DIM=BLOCK_DIM,
        )
        return out
