import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(embedding_weight, x, target, out,
                          embedding_dim, batch_size,
                          BLOCK_DIM: tl.constexpr, BLOCK_BATCH: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles BLOCK_BATCH batch elements
    batch_start = pid * BLOCK_BATCH
    dim_offsets = tl.arange(0, BLOCK_DIM)
    dim_mask = dim_offsets < embedding_dim

    total_sq = tl.zeros((BLOCK_BATCH,), dtype=tl.float32)
    for i in range(BLOCK_BATCH):
        batch_idx = batch_start + i
        if batch_idx < batch_size:
            row = tl.load(x + batch_idx)
            emb_row = tl.load(embedding_weight + row * embedding_dim + dim_offsets,
                              mask=dim_mask, other=0.0)
            target_row = tl.load(target + batch_idx * embedding_dim + dim_offsets,
                                 mask=dim_mask, other=0.0)
            diff = emb_row - target_row
            total_sq[i] = tl.sum(diff * diff)

    # Sum over all batch elements handled by this program, then normalize
    partial = tl.sum(total_sq) / (batch_size * embedding_dim)
    # Atomically accumulate into output
    tl.atomic_add(out, partial)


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
        batch_size = x.shape[0]
        embedding_dim = self.embedding_dim
        device = x.device

        # Initialize output to zero for atomic accumulation
        out = torch.zeros(1, device=device, dtype=torch.float32)

        BLOCK_BATCH = 8
        grid = ((batch_size + BLOCK_BATCH - 1) // BLOCK_BATCH,)
        _embedding_mse_kernel[grid](
            self.embedding.weight, x, target, out,
            embedding_dim, batch_size,
            BLOCK_DIM=16, BLOCK_BATCH=BLOCK_BATCH,
        )

        return out[0]
