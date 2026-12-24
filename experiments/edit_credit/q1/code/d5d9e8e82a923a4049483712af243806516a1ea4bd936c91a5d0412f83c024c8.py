import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_prod_kernel(
    weight_ptr,
    indices_ptr,
    out_ptr,
    EMBEDDING_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(indices_ptr + row)
    result = 1.0
    for c in tl.static_range(EMBEDDING_DIM):
        v = tl.load(weight_ptr + idx * EMBEDDING_DIM + c)
        result = result * v
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.randn(num_embeddings, embedding_dim))

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=self.weight.dtype)
        _embedding_prod_kernel[(x.shape[0],)](
            self.weight,
            x,
            out,
            EMBEDDING_DIM=self.embedding_dim,
        )
        return out
