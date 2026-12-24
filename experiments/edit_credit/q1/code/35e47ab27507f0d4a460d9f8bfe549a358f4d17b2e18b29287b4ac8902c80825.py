import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(weight_ptr, idx_ptr, out_ptr,
                          num_rows, embedding_dim,
                          BLOCK_DIM: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    offs = tl.arange(0, BLOCK_DIM)
    mask = offs < embedding_dim
    w = tl.load(weight_ptr + idx * embedding_dim + offs, mask=mask)
    w = tl.abs(w)
    tl.store(out_ptr + row * embedding_dim + offs, w, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        num_rows = x.shape[0]
        out = torch.empty((num_rows, self.embedding_dim),
                          dtype=weight.dtype, device=weight.device)
        if num_rows > 0:
            BLOCK_DIM = triton.next_power_of_2(self.embedding_dim)
            _embedding_abs_kernel[(num_rows,)](
                weight, x, out, num_rows, self.embedding_dim,
                BLOCK_DIM=BLOCK_DIM,
            )
        return out
