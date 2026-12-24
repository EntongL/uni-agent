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
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        x = x.contiguous()
        weight = self.embedding.weight
        out = torch.empty((x.numel(), weight.shape[1]),
                          dtype=weight.dtype, device=weight.device)
        BLOCK_DIM = triton.next_power_of_2(weight.shape[1])
        grid = (x.numel(),)
        _embedding_abs_kernel[grid](
            weight, x, out, weight.shape[1], x.numel(),
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
