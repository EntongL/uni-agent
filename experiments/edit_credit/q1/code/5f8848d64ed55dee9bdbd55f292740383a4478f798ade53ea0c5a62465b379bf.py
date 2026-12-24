import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_transpose_kernel(
    weight_ptr,      # [num_embeddings, embedding_dim]
    indices_ptr,     # [B]
    out_ptr,         # [embedding_dim, B]
    embedding_dim,
    B,
    BLOCK_E: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    pid_e = tl.program_id(0)
    pid_b = tl.program_id(1)

    e_offsets = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    b_offsets = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)

    e_mask = e_offsets < embedding_dim
    b_mask = b_offsets < B

    # Load indices for this block of batch: [BLOCK_B]
    idx_mask = b_mask
    indices = tl.load(indices_ptr + b_offsets, mask=idx_mask, other=0)  # [BLOCK_B]

    # For each (e, b) pair: out[e, b] = weight[indices[b], e]
    # We need to gather from weight along the embedding_dim axis for each index
    # weight shape: [num_embeddings, embedding_dim]
    # weight[indices[b], e_offsets] -> for each b, gather embedding_dim values

    # Build 2D indices: [BLOCK_B, BLOCK_E]
    # weight_idx = indices[b] * embedding_dim + e
    idx_2d = indices[:, None] * embedding_dim + e_offsets[None, :]  # [BLOCK_B, BLOCK_E]
    mask_2d = idx_mask[:, None] & e_mask[None, :]

    vals = tl.load(weight_ptr + idx_2d, mask=mask_2d, other=0.0)  # [BLOCK_B, BLOCK_E]

    # Transpose: out[e, b] = vals[b, e]
    vals_t = tl.trans(vals)  # [BLOCK_E, BLOCK_B]

    out_offsets = e_offsets[:, None] * B + b_offsets[None, :]  # [BLOCK_E, BLOCK_B]
    out_mask = e_mask[:, None] & b_mask[None, :]
    tl.store(out_ptr + out_offsets, vals_t, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x = x.reshape(-1)
        B = x.shape[0]
        embedding_dim = self.embedding_dim
        weight = self.embedding.weight  # [num_embeddings, embedding_dim]

        out = torch.empty((embedding_dim, B), dtype=weight.dtype, device=weight.device)

        BLOCK_E = triton.next_power_of_2(max(1, embedding_dim))
        BLOCK_B = min(triton.next_power_of_2(max(1, B)), 64)

        grid = (triton.cdiv(embedding_dim, BLOCK_E), triton.cdiv(B, BLOCK_B))
        _embedding_transpose_kernel[grid](
            weight, x, out,
            embedding_dim, B,
            BLOCK_E=BLOCK_E,
            BLOCK_B=BLOCK_B,
        )
        return out
