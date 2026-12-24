import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_rsqrt_kernel(embed_ptr, idx_ptr, out_ptr,
                         num_rows, embedding_dim,
                         BLOCK_E: tl.constexpr):
    row = tl.program_id(0)
    if row < num_rows:
        idx = tl.load(idx_ptr + row)
        cols = tl.arange(0, BLOCK_E)
        x = tl.load(embed_ptr + idx * embedding_dim + cols)
        s = tl.sum(x * x)
        out = x * tl.rsqrt(s + 1e-9)
        tl.store(out_ptr + row * embedding_dim + cols, out)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self._embedding_dim = embedding_dim

    def forward(self, x):
        out = torch.empty(x.shape + (self._embedding_dim,),
                          device=x.device, dtype=torch.float32)
        num_rows = x.numel()
        _embed_rsqrt_kernel[(num_rows,)](
            self.embedding.weight, x, out,
            num_rows, self._embedding_dim,
            BLOCK_E=self._embedding_dim,
        )
        return out
