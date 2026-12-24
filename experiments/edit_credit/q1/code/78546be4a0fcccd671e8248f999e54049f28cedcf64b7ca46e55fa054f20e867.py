import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_prod_kernel(
    weight_ptr,
    indices_ptr,
    out_ptr,
    embedding_dim,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(indices_ptr + row)
    cols = tl.arange(0, BLOCK_DIM)
    mask = cols < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + cols, mask=mask, other=1.0)
    result = tl.prod(vals, axis=0)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = torch.randn(num_embeddings, embedding_dim)

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=self.weight.dtype)
        block_dim = triton.next_power_of_2(self.embedding_dim)
        _embedding_prod_kernel[(x.shape[0],)](
            self.weight,
            x,
            out,
            self.embedding_dim,
            BLOCK_DIM=block_dim,
        )
        return out
