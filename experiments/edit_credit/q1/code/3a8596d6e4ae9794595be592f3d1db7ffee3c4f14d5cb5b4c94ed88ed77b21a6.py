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
):
    # Each program handles one batch row b.  It gathers the embedding row
    # weight[idx[b], :] (the nn.Embedding lookup) and reduces it with a
    # product over the embedding_dim axis (torch.prod(x, dim=1)).
    b = tl.program_id(0)
    idx = tl.load(idx_ptr + b)
    base = weight_ptr + idx * embedding_dim

    # Sequential left-to-right product over the embedding_dim axis.  This
    # mirrors torch.prod(dim=1) exactly (same fp32 multiply order) and needs
    # no tl.prod / log / exp, so it is numerically exact for these small
    # N(0,1) embedding values.
    acc = 1.0
    for d in tl.range(0, embedding_dim):
        acc = acc * tl.load(base + d)
    tl.store(out_ptr + b, acc)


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

        grid = (batch_size,)
        _embedding_prod_kernel[grid](
            weight, x, out, self.embedding_dim
        )
        return out
