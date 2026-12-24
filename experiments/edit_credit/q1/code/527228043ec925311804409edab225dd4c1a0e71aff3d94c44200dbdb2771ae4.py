import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(weight_ptr, x_ptr, target_ptr, out_ptr,
                          embedding_dim, num_rows, BLOCK_DIM: tl.constexpr):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    idx = tl.load(x_ptr + row)
    dim_off = tl.arange(0, BLOCK_DIM)
    dim_mask = dim_off < embedding_dim
    emb = tl.load(weight_ptr + idx * embedding_dim + dim_off,
                  mask=dim_mask, other=0.0)
    tgt = tl.load(target_ptr + row * embedding_dim + dim_off,
                  mask=dim_mask, other=0.0)
    diff = emb - tgt
    tl.store(out_ptr + row, tl.sum(diff * diff))


@triton.jit
def _reduce_mean_kernel(partial_ptr, out_ptr, num_rows, BLOCK: tl.constexpr):
    total = tl.zeros((), dtype=tl.float32)
    off = tl.arange(0, BLOCK)
    mask = off < num_rows
    total = tl.sum(tl.load(partial_ptr + off, mask=mask, other=0.0))
    tl.store(out_ptr, total / num_rows)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        if weight_initializer == "uniform":
            nn.init.uniform_(self.embedding.weight)
        elif weight_initializer == "normal":
            nn.init.normal_(self.embedding.weight)

    def forward(self, x, target):
        weight = self.embedding.weight
        num_rows = x.shape[0]
        partial = torch.empty(num_rows, device=x.device, dtype=torch.float32)
        _embedding_mse_kernel[(num_rows,)](
            weight, x, target, partial,
            self.embedding_dim, num_rows,
            BLOCK_DIM=32,
        )
        out = torch.empty((), device=x.device, dtype=torch.float32)
        _reduce_mean_kernel[(1,)](partial, out, num_rows, BLOCK=128)
        return out
