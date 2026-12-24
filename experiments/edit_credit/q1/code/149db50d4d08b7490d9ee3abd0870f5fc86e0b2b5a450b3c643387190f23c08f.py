import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_isinf_kernel(
    weight_ptr,
    indices_ptr,
    out_ptr,
    embedding_dim,
    num_rows,
    BLOCK_DIM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    idx = tl.load(indices_ptr + row)
    dim = tl.arange(0, BLOCK_DIM)
    mask = dim < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + dim, mask=mask, other=0.0)
    result = tl.isinf(vals)
    tl.store(out_ptr + row * embedding_dim + dim, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        out = torch.empty(
            (x.shape[0], self.embedding_dim),
            dtype=torch.bool,
            device=x.device,
        )
        num_rows = x.shape[0]
        BLOCK_DIM = triton.next_power_of_2(self.embedding_dim)
        grid = (num_rows,)
        _embedding_isinf_kernel[grid](
            weight,
            x,
            out,
            self.embedding_dim,
            num_rows,
            BLOCK_DIM=BLOCK_DIM,
            BLOCK_ROWS=1,
        )
        return out
