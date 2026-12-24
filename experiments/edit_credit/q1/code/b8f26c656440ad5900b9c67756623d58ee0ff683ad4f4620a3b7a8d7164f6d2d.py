import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(weight_ptr, indices_ptr, add_ptr, x_ptr,
                          embedding_dim,
                          BLOCK_E: tl.constexpr, BLOCK_D: tl.constexpr):
    # One program handles one sequence position (row).  Gather the embedding
    # row for this position's token id, add the broadcast add_value, and write
    # the result into x_ptr (a fresh tensor) in place.
    e = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    dmask = d < embedding_dim
    idx = tl.load(indices_ptr + e).to(tl.int64)
    w = tl.load(weight_ptr + idx * embedding_dim + d, mask=dmask, other=0.0)
    add = tl.load(add_ptr + d, mask=dmask, other=0.0)
    vals = w + add
    tl.store(x_ptr + e * embedding_dim + d, vals, mask=dmask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        out = torch.empty_like(x)  # fresh tensor; never return the input x
        B, S, D = x.shape
        weight = self.embedding.weight
        flat_idx = indices.reshape(-1).contiguous()
        flat_out = out.reshape(-1)
        BLOCK_D = max(1, triton.next_power_of_2(D))
        _embedding_add_kernel[(B * S,)](
            weight, flat_idx, self.add_value, flat_out,
            D, BLOCK_D=BLOCK_D,
        )
        return out
