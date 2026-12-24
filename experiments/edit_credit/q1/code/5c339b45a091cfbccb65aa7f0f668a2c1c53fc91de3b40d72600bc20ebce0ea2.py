import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(idx_ptr, weight_ptr, target_ptr, out_ptr,
                          B, D, num_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < num_elements
    b = offs // D
    d = offs % D
    idx = tl.load(idx_ptr + b, mask=mask, other=0)
    emb = tl.load(weight_ptr + idx * D + d, mask=mask, other=0.0)
    tgt = tl.load(target_ptr + offs, mask=mask, other=0.0)
    diff = emb - tgt
    mse = tl.sum(diff * diff)
    tl.store(out_ptr + pid, mse)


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
        B = x.shape[0]
        D = self.embedding_dim
        num_elements = B * D
        BLOCK_SIZE = 64
        grid = (triton.cdiv(num_elements, BLOCK_SIZE),)
        partials = torch.empty(grid[0], device=x.device, dtype=target.dtype)
        _embedding_mse_kernel[grid](
            x, self.embedding.weight, target, partials,
            B, D, num_elements, BLOCK_SIZE=BLOCK_SIZE,
        )
        mse_loss = partials.sum() / num_elements
        return mse_loss
