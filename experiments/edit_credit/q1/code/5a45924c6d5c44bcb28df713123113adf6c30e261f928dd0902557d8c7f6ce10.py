import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_clip_kernel(
    idx_ptr,          # *i64  shape [N]
    weight_ptr,       # *fp32 shape [num_embeddings, embedding_dim]
    out_ptr,          # *fp32 shape [N, embedding_dim]
    max_norm,         # scalar upper bound (clip to <= max_norm)
    embedding_dim,    # int
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    mask = d < embedding_dim

    idx = tl.load(idx_ptr + row)          # scalar long index
    # gather the embedding row weight[idx, d]
    vals = tl.load(weight_ptr + idx * embedding_dim + d, mask=mask)

    # torch.clip(x, max=max_norm): cap upper bound only (no lower bound)
    vals = tl.minimum(vals, max_norm)

    tl.store(out_ptr + row * embedding_dim + d, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.max_norm = max_norm
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        device = x.device
        x_flat = x.reshape(-1)
        N = x_flat.numel()
        out_shape = list(x.shape) + [self.embedding_dim]
        out = torch.empty(out_shape, dtype=weight.dtype, device=device)

        if N == 0:
            return out

        D = self.embedding_dim
        BLOCK_D = max(triton.next_power_of_2(D), 1)
        out_flat = out.reshape(-1, D)

        _embedding_clip_kernel[(N,)](
            x_flat, weight, out_flat,
            self.max_norm, D,
            BLOCK_D=BLOCK_D,
        )
        return out
