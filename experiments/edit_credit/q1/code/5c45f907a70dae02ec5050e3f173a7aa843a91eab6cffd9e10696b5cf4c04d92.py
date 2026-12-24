import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_prod_kernel(
    weight_ptr,   # embedding weight, contiguous (num_embeddings, embedding_dim)
    idx_ptr,      # integer indices, shape (batch_size,)
    out_ptr,      # output, shape (batch_size,)
    embedding_dim,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles one batch row b.  It gathers the embedding row
    # weight[idx[b], :] (the nn.Embedding lookup) and reduces it with a
    # product over the embedding_dim axis (torch.prod(x, dim=1)).
    b = tl.program_id(0)
    idx = tl.load(idx_ptr + b)

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < embedding_dim
    # weight is row-major (num_embeddings, embedding_dim); row idx starts at
    # idx * embedding_dim.  Gather the whole row and reduce with a product.
    vals = tl.load(weight_ptr + idx * embedding_dim + offs, mask=mask, other=1.0)
    prod = tl.prod(vals, axis=0)
    tl.store(out_ptr + b, prod)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        # Mirror the reference nn.Embedding parameter (same shape/dtype/device).
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        weight = self.embedding.weight
        x = x.contiguous()
        batch_size = x.shape[0]
        out = torch.empty((batch_size,), dtype=weight.dtype, device=weight.device)

        BLOCK_SIZE = triton.next_power_of_2(self.embedding_dim)
        grid = (batch_size,)
        _embedding_prod_kernel[grid](
            weight, x, out, self.embedding_dim, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
