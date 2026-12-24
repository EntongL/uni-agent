import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_kernel(emb_ptr, out_ptr, emb_dim, BLOCK: tl.constexpr):
    # one program per output position; emb shape (L, emb_dim); sum over emb_dim
    row = tl.program_id(0)
    base = emb_ptr + row * emb_dim
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    offs = tl.arange(0, BLOCK)
    mask = offs < emb_dim
    v = tl.load(base + offs, mask=mask, other=0.0)
    acc = tl.sum(v)
    tl.store(out_ptr + row, acc)


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   L, k, n,
                   BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # x: (L,) vector, w: (n, k) row-major, b: (n,), out: (n,)
    # out[j] = sum_i x[i] * w[j, i] + b[j]; here k == L
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for kk in range(0, k, BLOCK_K):
        offs_k = kk + tl.arange(0, BLOCK_K)
        mask_k = offs_k < k
        xv = tl.load(x_ptr + offs_k, mask=mask_k, other=0.0)
        wv = tl.load(w_ptr + offs_n[:, None] * k + offs_k[None, :],
                     mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.sum(wv * xv[None, :], axis=1)
    boffs = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc += boffs
    out = acc.to(x_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_n, out, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, hidden_dim)
        self.embedding = nn.Embedding(input_dim, embedding_dim)
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim

    def forward(self, x):
        # x: 1-D (L,) int indices; reference sums over the embedding dim (dim=1)
        emb = self.embedding(x)  # (L, emb_dim)
        L = emb.shape[0]
        k = self.input_dim        # linear in_features == L
        n = self.hidden_dim
        emb_dim = self.embedding_dim

        summed = torch.empty((L,), device=emb.device, dtype=emb.dtype)
        BLOCK = max(16, triton.next_power_of_2(emb_dim))
        _sum_kernel[(L,)](emb, summed, emb_dim, BLOCK=BLOCK)

        out = torch.empty((n,), device=emb.device, dtype=emb.dtype)
        BN = min(128, max(16, triton.next_power_of_2(n)))
        BK = min(32, max(16, triton.next_power_of_2(k)))
        grid = (triton.cdiv(n, BN),)
        _linear_kernel[grid](summed, self.linear.weight, self.linear.bias, out,
                             L, k, n, BLOCK_N=BN, BLOCK_K=BK)
        return out
