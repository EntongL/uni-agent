import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _embed_logical_or_kernel(
    emb_ptr,          # (V, D) fp32
    x_idx_ptr,        # (N,) i64
    y_idx_ptr,        # (N,) i64
    out_ptr,          # (N, D) bool
    N, D,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_n = offs_n < N
    mask_d = offs_d < D
    mask2d = mask_n[:, None] & mask_d[None, :]

    xi = tl.load(x_idx_ptr + offs_n, mask=mask_n, other=0)
    yi = tl.load(y_idx_ptr + offs_n, mask=mask_n, other=0)

    a_ptrs = emb_ptr + xi[:, None] * D + offs_d[None, :]
    b_ptrs = emb_ptr + yi[:, None] * D + offs_d[None, :]
    a = tl.load(a_ptrs, mask=mask2d, other=0.0)
    b = tl.load(b_ptrs, mask=mask2d, other=0.0)

    res = (a != 0.0) | (b != 0.0)

    out_ptrs = out_ptr + offs_n[:, None] * D + offs_d[None, :]
    tl.store(out_ptrs, res.to(tl.int8), mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

    def forward(self, x, y):
        emb = self.embedding.weight  # (V, D) fp32
        N = x.shape[0]
        D = self.embedding_dim

        x_idx = x.reshape(-1).contiguous()
        y_idx = y.reshape(-1).contiguous()
        if x_idx.dtype != torch.int64:
            x_idx = x_idx.to(torch.int64)
        if y_idx.dtype != torch.int64:
            y_idx = y_idx.to(torch.int64)

        out = torch.empty((N, D), dtype=torch.bool, device=emb.device)

        BLOCK_N = 4
        BLOCK_D = 64
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(D, BLOCK_D))
        _embed_logical_or_kernel[grid](
            emb, x_idx, y_idx, out,
            N, D,
            BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
        )

        return out
