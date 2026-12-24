import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_transpose_kernel(
    weight_ptr,      # [num_embeddings, embedding_dim]
    indices_ptr,     # [batch_size]
    out_ptr,         # [embedding_dim, batch_size]
    batch_size,
    embedding_dim,
    BLOCK_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)  # tile index along batch
    pid_d = tl.program_id(1)  # tile index along embedding_dim

    # offsets within the tile
    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

    # masks
    mask_b = offs_b < batch_size
    mask_d = offs_d < embedding_dim
    mask_2d = mask_b[:, None] & mask_d[None, :]

    # load indices: [BLOCK_B]
    idx = tl.load(indices_ptr + offs_b, mask=mask_b, other=0)  # [BLOCK_B]

    # We need out[d, b] = weight[idx[b], d]
    # For each (d, b) pair: weight[idx[b], d]
    # weight pointer: weight_ptr + idx[b] * embedding_dim + d
    # idx shape [BLOCK_B], d shape [BLOCK_D]
    # We want a 2D tile [BLOCK_D, BLOCK_B] where element [di, bi] = weight[idx[bi], d[di]]

    # Expand: idx_2d [1, BLOCK_B], d_2d [BLOCK_D, 1]
    idx_2d = idx[None, :]  # [1, BLOCK_B]
    d_2d = offs_d[:, None]  # [BLOCK_D, 1]

    # weight address: weight_ptr + idx * embedding_dim + d
    # shape: [BLOCK_D, BLOCK_B]
    w_ptrs = weight_ptr + idx_2d * embedding_dim + d_2d

    # load: [BLOCK_D, BLOCK_B]
    vals = tl.load(w_ptrs, mask=mask_2d.T, other=0.0)  # mask_d[:,None] & mask_b[None,:]

    # store to out[d, b]
    out_ptrs = out_ptr + offs_d[:, None] * batch_size + offs_b[None, :]
    tl.store(out_ptrs, vals, mask=mask_d[:, None] & mask_b[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight  # [num_embeddings, embedding_dim]
        batch_size = x.shape[0]
        embedding_dim = self.embedding_dim

        out = torch.empty((embedding_dim, batch_size), dtype=weight.dtype, device=weight.device)

        BLOCK_B = triton.next_power_of_2(max(1, batch_size))
        BLOCK_D = triton.next_power_of_2(max(1, embedding_dim))

        grid = (triton.cdiv(batch_size, BLOCK_B), triton.cdiv(embedding_dim, BLOCK_D))
        _embedding_transpose_kernel[grid](
            weight, x, out,
            batch_size, embedding_dim,
            BLOCK_B=BLOCK_B, BLOCK_D=BLOCK_D,
        )
        return out
