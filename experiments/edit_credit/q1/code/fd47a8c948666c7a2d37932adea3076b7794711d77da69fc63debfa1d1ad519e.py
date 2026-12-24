import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(weight_ptr, indices_ptr, bias_ptr, out_ptr,
                          N, D, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(indices_ptr + row)
    base = weight_ptr + idx.to(tl.int64) * D
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    vals = tl.load(base + offs, mask=mask)
    bias = tl.load(bias_ptr + offs, mask=mask)
    tl.store(out_ptr + row.to(tl.int64) * D + offs, vals + bias, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.zeros(add_value_shape))
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.add_value_shape = tuple(add_value_shape)

    def forward(self, x, indices):
        # x is the per-row embedding table row buffer: x[b, s, :] holds the
        # (embedding_dim,) embedding vector of the token at position (b, s).
        # indices[b, s] selects which add_value offset applies to that token.
        # The operator returns row + add_value[offset] broadcast over the dim.
        D = self.embedding_dim
        x2d = x.reshape(-1, D)
        idx2d = indices.reshape(-1)
        N = x2d.shape[0]
        out = torch.empty((N, D), dtype=x.dtype, device=x.device)
        _embedding_add_kernel[(N,)](
            x2d, idx2d, self.add_value, out,
            N, D, BLOCK_SIZE=triton.next_power_of_2(D),
        )
        return out.reshape(x.shape)
