import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_pad_kernel(
    token_ids, embedding, out,
    seq_len, embedding_dim,
    pad_left, pad_right, padding_value,
    BLOCK_DIM: tl.constexpr,
):
    # Each program handles one output sequence position (row).
    # ConstantPad1d pads the LAST dimension of a 2D tensor.
    # Input to padder: [seq_len, embedding_dim]
    # Output: [seq_len, embedding_dim + pad_left + pad_right]
    # Padded layout per row: [pad_left zeros | embedding_dim values | pad_right zeros]
    row = tl.program_id(0)
    token_id = tl.load(token_ids + row)
    out_dim = embedding_dim + pad_left + pad_right

    dim_offsets = tl.arange(0, BLOCK_DIM)
    # Mask for valid output dimensions
    out_mask = dim_offsets < out_dim
    # For each output dim position, determine if it's in the embedding region
    # Embedding values are at positions [pad_left, pad_left + embedding_dim)
    emb_pos = dim_offsets - pad_left
    is_emb = (emb_pos >= 0) & (emb_pos < embedding_dim)
    # Load embedding values (clamp emb_pos to avoid OOB)
    safe_emb_pos = tl.where(is_emb, emb_pos, 0)
    emb_val = tl.load(embedding + token_id * embedding_dim + safe_emb_pos,
                      mask=out_mask, other=0.0)
    # Select: embedding value if in emb region, else padding_value
    result = tl.where(is_emb, emb_val, padding_value)
    tl.store(out + row * out_dim + dim_offsets, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_size, padding_value):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_size = padding_size
        self.padding_value = padding_value
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[0]
        pad_left, pad_right = self.padding_size
        embedding_dim = self.embedding_dim
        out_dim = embedding_dim + pad_left + pad_right

        # Ensure embedding weight is on the same device as input
        emb_weight = self.embedding.weight
        if emb_weight.device != x.device:
            emb_weight = emb_weight.to(x.device)

        out = torch.empty((seq_len, out_dim), dtype=emb_weight.dtype,
                          device=x.device)

        # Compute BLOCK_DIM as next power of 2 >= out_dim without a while loop
        BLOCK_DIM = 1 << (out_dim - 1).bit_length()

        grid = (seq_len,)
        _embedding_pad_kernel[grid](
            x, emb_weight, out,
            seq_len, embedding_dim,
            pad_left, pad_right, self.padding_value,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
