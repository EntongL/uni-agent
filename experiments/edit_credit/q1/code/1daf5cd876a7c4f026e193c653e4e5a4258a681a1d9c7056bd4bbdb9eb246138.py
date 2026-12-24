import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(embedding_weight, x, target, out,
                           embedding_dim, num_elements,
                           BLOCK_E: tl.constexpr, BLOCK_B: tl.constexpr):
    # Single program: loop over batch in tiles of BLOCK_B
    total = tl.zeros((), dtype=tl.float32)
    for b_start in range(0, num_elements, BLOCK_B):
        b_offsets = b_start + tl.arange(0, BLOCK_B)
        b_mask = b_offsets < num_elements
        rows = tl.load(x + b_offsets, mask=b_mask, other=0)
        cols = tl.arange(0, BLOCK_E)
        e_mask = cols < embedding_dim
        # rows shape: [BLOCK_B], cols shape: [BLOCK_E]
        # emb shape: [BLOCK_B, BLOCK_E]
        emb = tl.load(embedding_weight + rows[:, None] * embedding_dim + cols[None, :],
                      mask=b_mask[:, None] & e_mask[None, :], other=0.0)
        tgt = tl.load(target + b_offsets[:, None] * embedding_dim + cols[None, :],
                      mask=b_mask[:, None] & e_mask[None, :], other=0.0)
        diff = emb - tgt
        total += tl.sum(diff * diff)
    tl.store(out, total / (num_elements * embedding_dim))


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        if weight_initializer == "uniform":
            nn.init.uniform_(self.embedding.weight)
        elif weight_initializer == "normal":
            nn.init.normal_(self.embedding.weight)
        self._embedding_dim = embedding_dim

    def forward(self, x, target):
        batch_size = x.shape[0]
        embedding_dim = self._embedding_dim
        result = torch.empty((), device=x.device, dtype=torch.float32)
        _embedding_mse_kernel[(1,)](
            self.embedding.weight, x, target, result,
            embedding_dim, batch_size,
            BLOCK_E=16, BLOCK_B=64,
        )
        return result
