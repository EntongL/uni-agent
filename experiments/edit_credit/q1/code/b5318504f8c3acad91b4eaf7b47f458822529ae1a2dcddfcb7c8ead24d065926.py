import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_gather_kernel(
    x_ptr,            # int64 [B, S] token ids
    weight_ptr,       # float32 [E, D] embedding table
    indices_ptr,      # int64 [B, I] index into sequence dim
    out_ptr,          # float32 [B, I, D]
    S, I, D,
    BLOCK_I: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_d = tl.program_id(2)

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

    mask_i = offs_i < I

    # sequence positions for each i
    seq_pos = tl.load(indices_ptr + b * I + offs_i, mask=mask_i, other=0)

    # token id at that sequence position
    tok = tl.load(x_ptr + b * S + seq_pos, mask=mask_i, other=0)

    # gather embedding rows: for each (i, d) we need weight[tok[i], d]
    # weight layout [E, D]: element (e, d) at weight_ptr + e * D + d
    w_ptrs = weight_ptr + tok[:, None] * D + offs_d[None, :]
    w = tl.load(w_ptrs, mask=mask_i[:, None], other=0.0)

    out_ptrs = out_ptr + b * I * D + offs_i[:, None] * D + offs_d[None, :]
    tl.store(out_ptrs, w, mask=mask_i[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, index_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.index_dim = index_dim
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x, indices):
        weight = self.embedding.weight  # [E, D]
        B, S = x.shape
        I = indices.shape[1]
        D = self.embedding_dim

        out = torch.empty((B, I, D), dtype=weight.dtype, device=weight.device)

        BLOCK_I = 16
        BLOCK_D = 128
        grid = (B, triton.cdiv(I, BLOCK_I), triton.cdiv(D, BLOCK_D))
        _emb_gather_kernel[grid](
            x, weight, indices, out,
            S, I, D,
            BLOCK_I=BLOCK_I, BLOCK_D=BLOCK_D,
        )
        return out
