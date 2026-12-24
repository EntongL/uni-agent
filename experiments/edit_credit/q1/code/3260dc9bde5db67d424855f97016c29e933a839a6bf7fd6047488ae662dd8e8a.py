import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    weight_ptr, indices_ptr, out_ptr,
    embedding_dim, seq_len,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= seq_len:
        return
    idx = tl.load(indices_ptr + row)
    cols = tl.arange(0, BLOCK_DIM)
    mask = cols < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + cols, mask=mask, other=0.0)
    vals = tl.abs(vals)
    tl.store(out_ptr + row * embedding_dim + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        weight = self.embedding.weight
        out = torch.empty(
            (x.shape[0], weight.shape[1]),
            device=x.device, dtype=weight.dtype,
        )
        seq_len = x.shape[0]
        BLOCK_DIM = 128
        grid = (seq_len,)
        _embedding_abs_kernel[grid](
            weight, x, out,
            weight.shape[1], seq_len,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
