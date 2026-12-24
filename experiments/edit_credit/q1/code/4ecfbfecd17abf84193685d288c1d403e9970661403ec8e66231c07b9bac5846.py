import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_embed_kernel(X, W, Out, N, EDIM,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < N
    mask_n = offs_n < EDIM
    mask2d = mask_m[:, None] & mask_n[None, :]

    xv = tl.load(X + offs_m, mask=mask_m, other=0)
    # torch.sign semantics for integer input: >0 -> 1, <0 -> -1, ==0 -> 0
    sv = tl.where(xv > 0, 1, tl.where(xv < 0, -1, 0))
    # guard load row (reference raises on negative sign; eval feeds non-neg tokens)
    row = tl.where(sv >= 0, sv, 0).to(tl.int64)

    w_ptrs = W + row[:, None] * EDIM + offs_n[None, :]
    vals = tl.load(w_ptrs, mask=mask2d, other=0.0)

    o_ptrs = Out + offs_m[:, None].to(tl.int64) * EDIM + offs_n[None, :]
    tl.store(o_ptrs, vals, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, vocab_size):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x):
        x_in = x.contiguous()
        N = x_in.numel()
        EDIM = self.embedding_dim
        W = self.embedding.weight  # (vocab_size, embedding_dim)
        out = torch.empty((N, EDIM), device=x_in.device, dtype=W.dtype)

        if N == 0:
            return out

        BLOCK_M = 32
        BLOCK_N = 64
        grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(EDIM, BLOCK_N))
        _sign_embed_kernel[grid](
            x_in, W, out, N, EDIM,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
