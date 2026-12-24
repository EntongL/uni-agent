import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_ceil_clamp_kernel(
    weight_ptr,
    idx_ptr,
    out_ptr,
    max_val,
    M,
    D,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

    m_mask = offs_m < M

    idx = tl.load(idx_ptr + offs_m, mask=m_mask, other=0)

    # weight shape [N, D]; row = idx, col = offs_d
    w_ptrs = weight_ptr + idx[:, None] * D + offs_d[None, :]
    w = tl.load(w_ptrs, mask=m_mask[:, None], other=0.0)

    w = tl.ceil(w)
    w = tl.minimum(w, max_val)

    out_ptrs = out_ptr + offs_m[:, None] * D + offs_d[None, :]
    tl.store(out_ptrs, w, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_val):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.max_val = max_val
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, x):
        weight = self.embedding.weight
        M = x.shape[0]
        D = self.embedding_dim
        out = torch.empty((M, D), device=x.device, dtype=weight.dtype)

        BLOCK_M = 16
        BLOCK_D = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(D, BLOCK_D))
        _emb_ceil_clamp_kernel[grid](
            weight, x, out, self.max_val, M, D,
            BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D,
        )
        return out
