import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(weight_ptr, indices_ptr, out_ptr, embedding_dim,
                          num_rows, BLOCK_DIM: tl.constexpr):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    idx = tl.load(indices_ptr + row)
    cols = tl.arange(0, BLOCK_DIM)
    vals = tl.load(weight_ptr + idx * embedding_dim + cols)
    tl.store(out_ptr + row * embedding_dim + cols, tl.abs(vals))


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = torch.empty(num_embeddings, embedding_dim, dtype=torch.float32)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.numel(), self.embedding_dim),
                          dtype=self.weight.dtype, device=self.weight.device)
        BLOCK_DIM = triton.next_power_of_2(self.embedding_dim)
        grid = (x.numel(),)
        _embedding_abs_kernel[grid](
            self.weight, x, out, self.embedding_dim, x.numel(),
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
