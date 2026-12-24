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
    BLOCK_E: tl.constexpr,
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
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = torch.empty(num_embeddings, embedding_dim)
        torch.nn.init.normal_(self.weight)

    def forward(self, x):
        x = x.reshape(-1)
        seq_len = x.shape[0]
        out = torch.empty((seq_len, self.embedding_dim), dtype=self.weight.dtype, device=x.device)
        grid = (seq_len * self.embedding_dim,)
        _embedding_abs_kernel[grid](
            self.weight,
            x,
            out,
            self.num_embeddings,
            self.embedding_dim,
            seq_len,
            BLOCK_E=1,
        )
        return out
