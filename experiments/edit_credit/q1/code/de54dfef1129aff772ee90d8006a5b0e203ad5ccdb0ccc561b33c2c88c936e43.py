import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(embedding_ptr, x_ptr, target_ptr, out_ptr,
                          embedding_dim, num_rows,
                          BLOCK_ROWS: tl.constexpr, BLOCK_DIM: tl.constexpr):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    idx = tl.load(x_ptr + row)
    dim_off = tl.arange(0, BLOCK_DIM)
    dim_mask = dim_off < embedding_dim
    emb = tl.load(embedding_ptr + idx * embedding_dim + dim_off,
                  mask=dim_mask, other=0.0)
    tgt = tl.load(target_ptr + row * embedding_dim + dim_off,
                  mask=dim_mask, other=0.0)
    diff = emb - tgt
    mse = tl.sum(diff * diff) / embedding_dim
    tl.store(out_ptr, mse)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.register_buffer("weight", torch.empty(num_embeddings, embedding_dim,
                                                   dtype=torch.float32))
        if weight_initializer == "uniform":
            nn.init.uniform_(self.weight)
        elif weight_initializer == "normal":
            nn.init.normal_(self.weight)

    def forward(self, x, target):
        out = torch.empty((), device=x.device, dtype=torch.float32)
        num_rows = x.shape[0]
        BLOCK_DIM = 16
        grid = (1,)
        _embedding_mse_kernel[grid](
            self.weight, x, target, out,
            self.embedding_dim, num_rows,
            BLOCK_ROWS=1, BLOCK_DIM=BLOCK_DIM,
        )
        return out
