import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_rsqrt_sum_kernel(
    data,
    out,
    num_rows,
    embedding_dim,
    BLOCK_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    offs = tl.arange(0, BLOCK_DIM)
    ptr = data + row * embedding_dim + offs
    x = tl.load(ptr)
    ss = tl.sum(x * x)
    scale = tl.rsqrt(ss + 1e-9)
    tl.store(out + row * embedding_dim + offs, x * scale)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x = x.reshape(-1)
        num_rows = x.numel() // self.embedding_dim
        out = torch.empty_like(x)
        BLOCK_DIM = triton.next_power_of_2(self.embedding_dim)
        _row_rsqrt_sum_kernel[(num_rows,)](
            x,
            out,
            num_rows,
            self.embedding_dim,
            BLOCK_DIM=BLOCK_DIM,
        )
        return out
