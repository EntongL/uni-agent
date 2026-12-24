import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(embed_ptr, idx_ptr, out_ptr,
                           num_idx, embedding_dim,
                           BLOCK_DIM: tl.constexpr):
    pid = tl.program_id(0)
    idx = tl.load(idx_ptr + pid)
    dim = tl.arange(0, BLOCK_DIM)
    mask = dim < embedding_dim
    vals = tl.load(embed_ptr + idx * embedding_dim + dim, mask=mask, other=0.0)
    tl.store(out_ptr + pid * embedding_dim + dim, tl.abs(vals), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], self.embedding_dim),
                          dtype=self.embedding.weight.dtype,
                          device=self.embedding.weight.device)
        num_idx = x.shape[0]
        BLOCK_DIM = triton.next_power_of_2(self.embedding_dim)
        _embedding_abs_kernel[(num_idx,)](
            self.embedding.weight, x, out,
            num_idx, self.embedding_dim,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
