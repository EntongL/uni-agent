import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Fused embedding-lookup + broadcast add.
#
# Matches the reference operator exactly:
#   x = F.embedding(indices, self.embedding.weight)   # (..., E) -> (..., D)
#   x = torch.add(x, self.add_value)                  # (D,) broadcast add
#
# Each (batch, seq) token row r reads one embedding row idx[r] and adds the
# same (D,) parameter, so rows are independent.  Grid = (token_rows, 1)
# computed directly from the index tensor's numel (no min() wrap, no fixed
# 256-program loop).  The kernel body is the whole operator: tl.load the index,
# gather the embedding row, tl.load the (D,) parameter, add, tl.store.


@triton.jit
def _embed_add_kernel(idx_ptr, emb_ptr, add_ptr, out_ptr, D,
                      BLOCK_D: tl.constexpr):
    r = tl.program_id(0)
    idx = tl.load(idx_ptr + r)
    d = tl.arange(0, BLOCK_D)
    e = tl.load(emb_ptr + idx * D + d)
    a = tl.load(add_ptr + d)
    tl.store(out_ptr + r * D + d, e + a)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x, indices):
        weight = self.embedding.weight
        D = weight.shape[1]
        idx = indices.reshape(-1)
        rows = idx.numel()
        out = torch.empty((rows, D), dtype=weight.dtype, device=weight.device)
        _embed_add_kernel[(rows, 1)](
            idx, weight, self.add_value, out, D, BLOCK_D=D)
        return out.reshape(indices.shape + (D,))


if __name__ == "__main__":
    pass
