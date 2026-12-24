import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_sum_linear_kernel(IDX, EMB, W, B, Y,
                                 M, S, N, K,
                                 BS: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                                 CK: tl.constexpr):
    # Fused: out[m, n] = sum_s EMB[idx[m, s], :] @ W.T + b
    # IDX: [M, S] int32 indices (row-major, contiguous)
    # EMB: [input_dim, embedding_dim]  (embedding_dim == K == CK)
    # W:   [N, K] linear weight (row-major)
    # B:   [N]
    # Y:   [M, N]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BS + tl.arange(0, BS)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    # Gather summed embedding row: x[m, k] = sum_s EMB[idx[m, s], k]
    # x: [BS, CK]
    x = tl.zeros((BS, CK), dtype=tl.float32)
    for s in range(0, S):
        idx = tl.load(IDX + offs_m * S + s, mask=mask_m, other=0)
        e_ptrs = EMB + idx[:, None] * K + tl.arange(0, CK)[None, :]
        e = tl.load(e_ptrs, mask=mask_m[:, None], other=0.0)
        x += e

    # GEMM: acc[m, n] = sum_k x[m, k] * W[n, k]
    acc = tl.zeros((BS, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        # x tile [BS, BK] (zero the out-of-range tail)
        x_tile = tl.where(mask_k[None, :], x, 0.0)
        # w tile [BN, BK]
        w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]
        w = tl.load(w_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(x_tile, tl.trans(w))

    b = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc = acc + b[None, :]

    out_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(Y.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        # Linear weight/bias (N=hidden_dim, K=embedding_dim)
        self.linear_weight = nn.Parameter(torch.empty(hidden_dim, embedding_dim))
        self.linear_bias = nn.Parameter(torch.empty(hidden_dim))
        # Embedding table (input_dim, embedding_dim)
        self.emb_table = nn.Parameter(torch.empty(input_dim, embedding_dim))
        # init
        nn.init.kaiming_uniform_(self.linear_weight, a=5 ** 0.5)
        bound = (1.0 / embedding_dim) ** 0.5
        nn.init.uniform_(self.linear_bias, -bound, bound)
        nn.init.normal_(self.emb_table, mean=0.0, std=1.0)

    def forward(self, x):
        idx = x.contiguous()
        if idx.dim() == 1:
            M, S = 1, idx.shape[0]
            idx = idx.reshape(1, S)
        else:
            M, S = idx.shape
        K = self.embedding_dim
        N = self.hidden_dim
        dev = idx.device

        idx32 = idx.to(torch.int32).contiguous()
        out = torch.empty((M, N), device=dev, dtype=self.linear_weight.dtype)

        BS = 16
        BN = 32
        BK = 32
        CK = _next_pow2(K)
        grid = (triton.cdiv(M, BS), triton.cdiv(N, BN))
        _embedding_sum_linear_kernel[grid](idx32, self.emb_table, self.linear_weight,
                                           self.linear_bias, out,
                                           M, S, N, K, BS=BS, BN=BN, BK=BK, CK=CK,
                                           num_warps=4)
        return out
