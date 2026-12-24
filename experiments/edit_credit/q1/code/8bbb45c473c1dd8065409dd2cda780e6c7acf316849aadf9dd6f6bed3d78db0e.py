import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(idx_ptr, weight_ptr, out_ptr, dim, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < dim
    w = tl.load(weight_ptr + idx * dim + cols, mask=mask, other=0.0)
    tl.store(out_ptr + row * dim + cols, tl.abs(w), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, dtype=torch.float32)
        )

    def forward(self, x):
        dim = self.embedding_dim
        out = torch.empty(x.shape + (dim,), device=x.device, dtype=self.weight.dtype)
        grid = (x.numel(),)
        BLOCK_D = triton.next_power_of_2(dim)
        _embedding_abs_kernel[grid](x, self.weight, out, dim, BLOCK_D=BLOCK_D)
        return out
