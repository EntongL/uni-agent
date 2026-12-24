import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(
    weight_ptr,   # *fp32 [num_embeddings, embedding_dim] (embedding table)
    x_ptr,        # *int64 [batch_size] (indices)
    target_ptr,   # *fp32 [batch_size, embedding_dim]
    out_ptr,      # *fp32 [1]
    batch_size,
    embedding_dim,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < embedding_dim

    idx = tl.load(x_ptr + b)

    w_row = weight_ptr + idx * embedding_dim
    w = tl.load(w_row + offs_d, mask=d_mask, other=0.0)
    t = tl.load(target_ptr + b * embedding_dim + offs_d, mask=d_mask, other=0.0)

    diff = w - t
    sum_sq = tl.sum(tl.where(d_mask, diff * diff, 0.0))

    tl.atomic_add(out_ptr, sum_sq)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        if weight_initializer == "uniform":
            nn.init.uniform_(self.embedding.weight)
        elif weight_initializer == "normal":
            nn.init.normal_(self.embedding.weight)

    def forward(self, x, target):
        x = x.reshape(-1)
        weight = self.embedding.weight
        batch_size = x.shape[0]
        embedding_dim = weight.shape[1]

        out = torch.zeros(1, dtype=weight.dtype, device=weight.device)

        # Power-of-2 block covering embedding_dim (16 for this operator).
        BLOCK_D = 32
        _embedding_mse_kernel[(batch_size,)](
            weight,
            x,
            target,
            out,
            batch_size,
            embedding_dim,
            BLOCK_D=BLOCK_D,
        )

        loss = out[0] / (batch_size * embedding_dim)
        return loss
