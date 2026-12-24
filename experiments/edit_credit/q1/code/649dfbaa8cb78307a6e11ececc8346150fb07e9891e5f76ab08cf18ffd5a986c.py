import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    x_ptr, weight_ptr, out_ptr,
    embedding_dim,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(x_ptr + row)
    dim_offsets = tl.arange(0, BLOCK_DIM)
    mask = dim_offsets < embedding_dim
    vals = tl.load(weight_ptr + idx * embedding_dim + dim_offsets, mask=mask, other=0.0)
    vals = tl.abs(vals)
    tl.store(out_ptr + row * embedding_dim + dim_offsets, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = torch.randn(num_embeddings, embedding_dim, dtype=torch.float32)

    def forward(self, x):
        x = x.to(torch.long)
        out = torch.empty((x.shape[0], self.embedding_dim), dtype=self.weight.dtype, device=x.device)
        grid = (x.shape[0],)
        _embedding_abs_kernel[grid](
            x, self.weight, out,
            self.embedding_dim,
            BLOCK_ROWS=1,
            BLOCK_DIM=triton.next_power_of_2(self.embedding_dim),
        )
        return out
