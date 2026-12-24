import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    weight_ptr,          # *float32, shape [num_embeddings, embedding_dim]
    idx_ptr,             # *int64, shape [seq_len]
    out_ptr,             # *float32, shape [seq_len, embedding_dim]
    seq_len,
    embedding_dim,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < embedding_dim

    idx = tl.load(idx_ptr + row)
    w_row = weight_ptr + idx * embedding_dim

    vals = tl.load(w_row + cols, mask=mask)
    vals = tl.abs(vals)
    tl.store(out_ptr + row * embedding_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        weight = self.embedding.weight
        x = x.contiguous()
        seq_len = x.shape[0]
        embedding_dim = weight.shape[1]
        out = torch.empty((seq_len, embedding_dim), device=weight.device, dtype=weight.dtype)

        BLOCK_SIZE = triton.next_power_of_2(embedding_dim)
        _embedding_abs_kernel[(seq_len,)](
            weight,
            x,
            out,
            seq_len,
            embedding_dim,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
