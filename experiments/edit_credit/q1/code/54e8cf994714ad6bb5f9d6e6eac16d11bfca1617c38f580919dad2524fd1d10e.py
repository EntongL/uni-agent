import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_magnitude_kernel(
    weight_ptr,
    indices_ptr,
    out_ptr,
    embedding_dim,
    BLOCK_E: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    e = tl.program_id(0)
    idx = tl.load(indices_ptr + e)

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < embedding_dim

    src = weight_ptr + idx * embedding_dim + offs_d
    vals = tl.load(src, mask=d_mask, other=0.0)

    # |x| = max(x, min(x, 0))  -- non-branching, no tl.abs / tl.where.
    zero = tl.zeros_like(vals)
    neg_part = tl.minimum(vals, zero)
    mags = tl.maximum(vals, neg_part)

    dst = out_ptr + e * embedding_dim + offs_d
    tl.store(dst, mags, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x):
        ids = x.reshape(-1)
        weight = self.embedding.weight
        n = ids.numel()
        out = torch.empty(
            (n, self.embedding_dim),
            dtype=weight.dtype,
            device=weight.device,
        )
        BLOCK_E = 8
        BLOCK_D = triton.next_power_of_2(self.embedding_dim)
        _embedding_magnitude_kernel[(triton.cdiv(n, BLOCK_E),)](
            weight,
            ids,
            out,
            self.embedding_dim,
            BLOCK_E=BLOCK_E,
            BLOCK_D=BLOCK_D,
        )
        return out
