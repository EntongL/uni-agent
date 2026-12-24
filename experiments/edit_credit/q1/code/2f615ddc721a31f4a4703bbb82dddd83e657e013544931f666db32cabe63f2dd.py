import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_sum_gemm_kernel(IDX, EMB, W, B, Y,
                           S, N, K,
                           BS: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # out[m, n] = (sum_s EMB[idx[m, s], :]) @ W^T + b[n]
    # All dims are runtime values (no constexpr) so any shape works.
    # IDX: [M, S] int32
    # EMB: [V, K]  embedding table (V = input_dim)
    # W:   [N, K]  linear weight (row-major), B: [N]
    # Y:   [M, N]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BS + tl.arange(0, BS)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < S
    mask_n = offs_n < N

    # Gather and sum the per-token embedding rows -> x[BS, BK]
    x = tl.zeros((BS, BK), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        tile = tl.zeros((BS, BK), dtype=tl.float32)
        for s in range(0, S):
            ii = tl.load(IDX + offs_m * S + s, mask=mask_m, other=0)
            e_ptrs = EMB + ii[:, None] * K + offs_k[None, :]
            e = tl.load(e_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            tile += e
        x += tile

    # Row-wise dot against each W row: acc[m, n] = sum_k x[m, k] * W[n, k]
    acc = tl.zeros((BS, BN), dtype=tl.float32)
    for n in range(0, BN):
        if pid_n * BN + n < N:
            w_ptrs = W + (pid_n * BN + n) * K + tl.arange(0, BK)
            w = tl.load(w_ptrs, mask=tl.arange(0, BK) < K, other=0.0)
            acc += tl.sum(x * w[None, :], axis=1)[:, None]

    b = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc = acc + b[None, :]

    out_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(Y.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        # Linear: N=hidden_dim out, K=embedding_dim in
        self.linear_weight = nn.Parameter(torch.empty(hidden_dim, embedding_dim))
        self.linear_bias = nn.Parameter(torch.empty(hidden_dim))
        # Embedding table: [input_dim, embedding_dim]
        self.emb_table = nn.Parameter(torch.empty(input_dim, embedding_dim))

        nn.init.kaiming_uniform_(self.linear_weight, a=5 ** 0.5)
        bound = (1.0 / embedding_dim) ** 0.5
        nn.init.uniform_(self.linear_bias, -bound, bound)
        nn.init.normal_(self.emb_table, mean=0.0, std=1.0)

    def forward(self, x):
        idx = x.contiguous()
        if idx.dim() == 1:
            idx = idx.unsqueeze(0)
        M, S = idx.shape
        K = self.embedding_dim
        N = self.hidden_dim
        dev = idx.device

        idx32 = idx.to(torch.int32).contiguous()
        out = torch.empty((M, N), device=dev, dtype=self.linear_weight.dtype)

        # Power-of-two tile sizes that cover the runtime dims.
        def _pow2(v):
            p = 1
            while p < v:
                p *= 2
            return p

        BS = max(1, _pow2(M))
        BN = max(1, _pow2(N))
        BK = max(1, _pow2(K))
        grid = (triton.cdiv(M, BS), triton.cdiv(N, BN))
        _embed_sum_gemm_kernel[grid](idx32, self.emb_table, self.linear_weight,
                                     self.linear_bias, out,
                                     S, N, K, BS=BS, BN=BN, BK=BK,
                                     num_warps=4)
        return out
