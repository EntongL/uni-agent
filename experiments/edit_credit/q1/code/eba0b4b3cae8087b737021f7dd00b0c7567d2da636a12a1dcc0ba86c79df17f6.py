import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(W, idx, out,
                          num_embeddings, embedding_dim,
                          BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    i = tl.load(idx + row)
    i = tl.maximum(i, 0)
    i = tl.minimum(i, num_embeddings - 1)
    cols = tl.arange(0, BLOCK_D)
    base = i.to(tl.int64) * embedding_dim + cols
    vals = tl.load(W + base)
    vals = tl.abs(vals)
    obase = row.to(tl.int64) * embedding_dim + cols
    tl.store(out + obase, vals)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, dtype=torch.float32)
        )
        self.weight.data = nn.init.normal_(self.weight.data, 0.0, 1.0)

    def forward(self, x):
        x = x.reshape(-1)
        M = x.shape[0]
        D = self.embedding_dim
        out = torch.empty((M, D), dtype=self.weight.dtype, device=x.device)
        if M == 0:
            return out
        BLOCK_D = triton.next_power_of_2(D)
        _embedding_abs_kernel[(M,)](
            self.weight, x, out,
            self.num_embeddings, D,
            BLOCK_D=BLOCK_D,
        )
        return out
