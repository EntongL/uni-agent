import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    weight_ptr,
    indices_ptr,
    out_ptr,
    num_embeddings,
    embedding_dim,
    seq_len,
):
    pid = tl.program_id(0)
    row = pid // embedding_dim
    col = pid % embedding_dim
    if row >= seq_len:
        return
    idx = tl.load(indices_ptr + row)
    idx = tl.minimum(idx, num_embeddings - 1)
    value = tl.load(weight_ptr + idx * embedding_dim + col)
    tl.store(out_ptr + row * embedding_dim + col, tl.abs(value))


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        x = x.reshape(-1)
        seq_len = x.shape[0]
        weight = self.embedding.weight
        out = torch.empty((seq_len, weight.shape[1]), dtype=weight.dtype, device=x.device)
        grid = (seq_len * weight.shape[1],)
        _embedding_abs_kernel[grid](
            weight,
            x,
            out,
            weight.shape[0],
            weight.shape[1],
            seq_len,
        )
        return out
