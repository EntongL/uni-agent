import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    weight_ptr,          # (num_embeddings, embedding_dim)
    indices_ptr,         # (seq_len,) long
    out_ptr,             # (seq_len, embedding_dim)
    embedding_dim,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_D)
    mask = col < embedding_dim

    idx = tl.load(indices_ptr + row)
    weight_row = weight_ptr + idx * embedding_dim
    vals = tl.load(weight_row + col, mask=mask)
    vals = tl.abs(vals)
    out_ptr = out_ptr + row * embedding_dim
    tl.store(out_ptr + col, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        weight = self.embedding.weight
        seq_len = x.shape[0]
        embedding_dim = weight.shape[1]
        out = torch.empty(
            (seq_len, embedding_dim), dtype=weight.dtype, device=weight.device
        )
        if seq_len > 0:
            BLOCK_D = triton.next_power_of_2(embedding_dim)
            _embedding_abs_kernel[(seq_len,)](
                weight, x, out, embedding_dim, BLOCK_D=BLOCK_D
            )
        return out
