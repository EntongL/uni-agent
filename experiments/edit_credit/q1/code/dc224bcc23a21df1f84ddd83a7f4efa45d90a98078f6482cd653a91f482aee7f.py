import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_abs_kernel(
    weight_ptr, indices_ptr, out_ptr,
    seq_len, dim,
    BLOCK_IDX: tl.constexpr, BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(indices_ptr + row)
    dim_off = tl.arange(0, BLOCK_DIM)
    w = tl.load(weight_ptr + idx * dim + dim_off)
    tl.store(out_ptr + row * dim + dim_off, tl.abs(w))


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        out = torch.empty((x.shape[0], self.embedding.embedding_dim),
                          device=x.device, dtype=self.embedding.weight.dtype)
        dim = self.embedding.embedding_dim
        seq_len = x.shape[0]
        BLOCK_DIM = triton.next_power_of_2(dim)
        grid = (seq_len,)
        _embedding_abs_kernel[grid](
            self.embedding.weight, x, out,
            seq_len, dim,
            BLOCK_IDX=1, BLOCK_DIM=BLOCK_DIM,
        )
        return out
