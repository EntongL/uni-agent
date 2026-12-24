import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_all_kernel(idx_ptr, w_ptr, out_ptr, E, D,
                      BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)
    idx = tl.load(idx_ptr + r)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    # gather embedding row: w[idx, offs]
    vals = tl.load(w_ptr + idx * D + offs, mask=mask)
    # all() == every element nonzero. nonzero = (v != 0) -> 1/0
    nonzero = (vals != 0).to(tl.int32)
    # out-of-range lanes must not reduce the AND -> force to 1 (identity)
    nonzero = tl.where(mask, nonzero, 1)
    prod = tl.min(nonzero, 0)
    res = (prod == 1)
    tl.store(out_ptr + r, res)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.block_size = triton.next_power_of_2(max(1, embedding_dim))

    def forward(self, x):
        batch = x.shape[0]
        D = self.embedding_dim
        E = self.num_embeddings
        out = torch.empty((batch,), dtype=torch.bool, device=x.device)
        _embed_all_kernel[(batch,)](x, self.weight, out, E, D,
                                    BLOCK_SIZE=self.block_size)
        return out
