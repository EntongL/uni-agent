import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(
    weight_ptr, idx_ptr, target_ptr, out_ptr,
    embedding_dim: tl.constexpr, batch_size: tl.constexpr,
    BLOCK_B: tl.constexpr, BLOCK_E: tl.constexpr,
):
    idx = tl.load(idx_ptr + tl.arange(0, BLOCK_B), mask=tl.arange(0, BLOCK_B) < batch_size, other=0)
    rows = tl.arange(0, BLOCK_B)
    cols = tl.arange(0, BLOCK_E)
    mask_b = rows < batch_size
    mask_e = cols < embedding_dim
    w = tl.load(weight_ptr + idx[:, None] * embedding_dim + cols[None, :],
                mask=mask_b[:, None] & mask_e[None, :], other=0.)
    tgt = tl.load(target_ptr + rows[:, None] * embedding_dim + cols[None, :],
                  mask=mask_b[:, None] & mask_e[None, :], other=0.)
    diff = w - tgt
    loss = tl.sum(diff * diff) / (batch_size * embedding_dim)
    tl.store(out_ptr, loss)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        if weight_initializer == "uniform":
            nn.init.uniform_(self.embedding.weight)
        elif weight_initializer == "normal":
            nn.init.normal_(self.embedding.weight)

    def forward(self, x, target):
        weight = self.embedding.weight
        batch_size = x.shape[0]
        embedding_dim = self.embedding_dim
        out = torch.empty((), device=weight.device, dtype=weight.dtype)
        _embedding_mse_kernel[(1,)](weight, x, target, out,
                                     embedding_dim=embedding_dim,
                                     batch_size=batch_size,
                                     BLOCK_B=triton.next_power_of_2(batch_size),
                                     BLOCK_E=triton.next_power_of_2(embedding_dim))
        return out
