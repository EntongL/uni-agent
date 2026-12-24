import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_kernel(emb_ptr, out_ptr, seq_len, emb_dim, BLOCK: tl.constexpr):
    # one program per output row; emb shape (batch, seq_len, emb_dim)
    row = tl.program_id(0)
    base = emb_ptr + row * seq_len * emb_dim
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    offs = tl.arange(0, BLOCK)
    mask = offs < emb_dim
    for s in range(seq_len):
        v = tl.load(base + s * emb_dim + offs, mask=mask, other=0.0)
        acc += v
    tl.store(out_ptr + row * emb_dim + offs, acc, mask=mask)


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   batch, k, n,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # x: (batch, k) row-major, w: (n, k) row-major, b: (n,), out: (batch, n)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < batch
    mask_n = offs_n < n
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for kk in range(0, k, BLOCK_K):
        offs_k = kk + tl.arange(0, BLOCK_K)
        mask_k = offs_k < k
        a = tl.load(x_ptr + offs_m[:, None] * k + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * k + offs_k[:, None],
                    mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc += tl.dot(a, b)
    boffs = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc += boffs[None, :]
    out = acc.to(x_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_m[:, None] * n + offs_n[None, :],
             out, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, hidden_dim)
        self.embedding = nn.Embedding(input_dim, embedding_dim)
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim

    def forward(self, x):
        # x: (batch, seq_len) int indices; a 1-D input is a single sequence
        if x.dim() == 1:
            x = x.unsqueeze(0)
        batch = x.shape[0]
        seq_len = x.shape[1]
        k = self.embedding_dim
        n = self.hidden_dim

        emb = self.embedding(x)  # (batch, seq_len, emb_dim)
        summed = torch.empty((batch, k), device=emb.device, dtype=emb.dtype)
        BLOCK = max(16, triton.next_power_of_2(k))
        _sum_kernel[(batch,)](emb, summed, seq_len, k, BLOCK=BLOCK)

        out = torch.empty((batch, n), device=emb.device, dtype=emb.dtype)
        BM = max(16, triton.next_power_of_2(batch))
        BN = min(128, max(16, triton.next_power_of_2(n)))
        BK = min(32, max(16, triton.next_power_of_2(k)))
        grid = (triton.cdiv(batch, BM), triton.cdiv(n, BN))
        _linear_kernel[grid](summed, self.linear.weight, self.linear.bias, out,
                             batch, k, n, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        return out
