import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_embed_kernel(
    token_ptr,        # (B, S) int64
    weight_ptr,       # (E, D) fp32
    indices_ptr,      # (B, K) int64
    out_ptr,          # (B, K, D) fp32
    B, S, K, D,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    mask_d = offs_d < D

    # row ids (b,k)
    row_ids = pid_b * K + offs_k  # in [0, B*K)

    idx_k = tl.load(indices_ptr + row_ids, mask=mask_k, other=0)

    # for each k element gather token id -> weight row
    token_ids = tl.load(token_ptr + pid_b * S + idx_k, mask=mask_k, other=0)

    # gather BLOCK_K rows x BLOCK_D cols
    # build 2D index into weight: token_ids[:, None] * D + offs_d[None, :]
    w_idx = token_ids[:, None] * D + offs_d[None, :]
    w_mask = (mask_k[:, None]) & (mask_d[None, :])
    vals = tl.load(weight_ptr + w_idx, mask=w_mask, other=0.0)

    out_idx = row_ids[:, None] * D + offs_d[None, :]
    tl.store(out_ptr + out_idx, vals, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.index_dim = index_dim

    def forward(self, x, indices):
        B, S = x.shape
        K = indices.shape[1]
        D = self.embedding.embedding_dim

        x = x.contiguous()
        indices = indices.contiguous()
        weight = self.embedding.weight  # (E, D) fp32

        out = torch.empty((B, K, D), device=x.device, dtype=weight.dtype)

        BLOCK_D = 32
        BLOCK_K = 4

        grid = (B, triton.cdiv(D, BLOCK_D), triton.cdiv(K, BLOCK_K))
        _gather_embed_kernel[grid](
            x, weight, indices, out,
            B, S, K, D,
            BLOCK_K=BLOCK_K, BLOCK_D=BLOCK_D,
        )
        return out
