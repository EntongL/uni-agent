import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_mse_kernel(embedding_weight, x, target, out,
                          embedding_dim, batch_size,
                          BLOCK_DIM: tl.constexpr):
    pid = tl.program_id(0)
    batch_idx = pid
    if batch_idx < batch_size:
        row = tl.load(x + batch_idx)
        dim_offsets = tl.arange(0, BLOCK_DIM)
        mask = dim_offsets < embedding_dim
        emb_row = tl.load(embedding_weight + row * embedding_dim + dim_offsets,
                          mask=mask, other=0.0)
        target_row = tl.load(target + batch_idx * embedding_dim + dim_offsets,
                             mask=mask, other=0.0)
        diff = emb_row - target_row
        mse_contrib = tl.sum(diff * diff)
        tl.store(out + batch_idx, mse_contrib)


@triton.jit
def _reduce_kernel(partial_sums, out, batch_size, embedding_dim,
                   BLOCK: tl.constexpr):
    total = tl.zeros((), dtype=tl.float32)
    for i in range(0, batch_size, BLOCK):
        offsets = i + tl.arange(0, BLOCK)
        mask = offsets < batch_size
        vals = tl.load(partial_sums + offsets, mask=mask, other=0.0)
        total += tl.sum(vals)
    # MSELoss with default reduction='mean' divides by total number of elements
    result = total / (batch_size * embedding_dim)
    tl.store(out, result)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, num_embeddings, weight_initializer):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.weight = torch.empty(num_embeddings, embedding_dim, dtype=torch.float32)
        if weight_initializer == "uniform":
            torch.nn.init.uniform_(self.weight)
        elif weight_initializer == "normal":
            torch.nn.init.normal_(self.weight)

    def forward(self, x, target):
        batch_size = x.shape[0]
        embedding_dim = self.embedding_dim
        device = x.device

        partial_sums = torch.empty(batch_size, device=device, dtype=torch.float32)
        out = torch.empty(1, device=device, dtype=torch.float32)

        grid = (batch_size,)
        _embedding_mse_kernel[grid](
            self.weight, x, target, partial_sums,
            embedding_dim, batch_size,
            BLOCK_DIM=16,
        )

        _reduce_kernel[(1,)](
            partial_sums, out, batch_size, embedding_dim,
            BLOCK=64,
        )

        return out[0]
