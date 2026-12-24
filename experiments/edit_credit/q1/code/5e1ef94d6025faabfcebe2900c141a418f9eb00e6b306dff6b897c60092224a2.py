import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_rsqrt_sum_kernel(
    idx_ptr,
    weight_ptr,
    out_ptr,
    num_rows,
    embedding_dim,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(idx_ptr + row)
    cols = tl.arange(0, BLOCK_DIM)
    mask = cols < embedding_dim
    x = tl.load(weight_ptr + idx * embedding_dim + cols, mask=mask, other=0.0)
    ss = tl.sum(x * x, axis=0)
    scale = tl.rsqrt(ss + 1e-9)
    y = x * scale
    tl.store(out_ptr + row * embedding_dim + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        weight = self.embedding.weight
        flat = x.reshape(-1)
        num_rows = flat.numel()
        out = torch.empty((num_rows * self.embedding_dim,), dtype=weight.dtype, device=weight.device)
        BLOCK_DIM = triton.next_power_of_2(self.embedding_dim)
        _embed_rsqrt_sum_kernel[(num_rows,)](
            flat,
            weight,
            out,
            num_rows,
            self.embedding_dim,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
