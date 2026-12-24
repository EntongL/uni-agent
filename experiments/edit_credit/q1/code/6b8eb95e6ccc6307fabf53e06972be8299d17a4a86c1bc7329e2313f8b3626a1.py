import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bias_add_kernel(x_ptr, bias_ptr, out_ptr, D, BLOCK_SIZE: tl.constexpr):
    # One program handles one contiguous block of D (embedding_dim) floats,
    # i.e. one (batch, seq) row of a flattened (B, S, D) tensor.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    base = row.to(tl.int64) * D
    x = tl.load(x_ptr + base + offs, mask=mask)
    b = tl.load(bias_ptr + offs, mask=mask)
    tl.store(out_ptr + base + offs, x + b, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, add_value_shape):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.add_value_shape = tuple(add_value_shape)

    def forward(self, x, indices=None):
        # x is the (B, S, D) activation tensor; `indices` is retained only for
        # signature parity with the reference entry point. The operator adds the
        # per-dimension `add_value` broadcast across the leading dimensions.
        D = self.embedding_dim
        x2d = x.reshape(-1, D)
        rows = x2d.shape[0]
        out = torch.empty_like(x2d)
        _bias_add_kernel[(rows,)](
            x2d, self.add_value, out, D,
            BLOCK_SIZE=triton.next_power_of_2(D),
        )
        return out.reshape(x.shape)
