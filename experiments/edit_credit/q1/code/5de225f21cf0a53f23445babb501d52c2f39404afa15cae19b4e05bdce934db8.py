import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embedding_add_kernel(weight_ptr, indices_ptr, bias_ptr, out_ptr,
                          S, D, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(indices_ptr + row)
    base = weight_ptr + idx.to(tl.int64) * D
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    vals = tl.load(base + offs, mask=mask)
    bias = tl.load(bias_ptr + offs, mask=mask)
    out = vals + bias
    # out is contiguous B*S*D flat; row already encodes b*S+s
    tl.store(out_ptr + row.to(tl.int64) * D + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.add_value_shape = tuple(add_value_shape)

    def forward(self, x, indices):
        # Reference semantics: gather embedding rows by `indices`, add bias.
        # `x` is not used by the reference operator (kept for signature parity).
        D = self.embedding_dim
        S = indices.numel()
        flat_idx = indices.reshape(-1)
        out = torch.empty((S * D,), dtype=self.embedding.weight.dtype,
                          device=indices.device)
        _embedding_add_kernel[(S,)](
            self.embedding.weight, flat_idx, self.add_value, out,
            S, D, BLOCK_SIZE=triton.next_power_of_2(D),
        )
        return out
