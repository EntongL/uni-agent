import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_sum_gemm_kernel(IDX, EMB, W, B, Y,
                           S, N, K,
                           BS: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Reference:
    #   e = embedding(x)          -> [S, K]
    #   v = e.sum(dim=1)          -> [S]   (sum over embedding dim K)
    #   out = linear(v)           -> [N]   out[n] = sum_s v[s]*W[n,s] + b[n]
    # IDX: [S] int32 ; EMB: [V, K] ; W: [N, S] (Linear weight, row-major) ; B: [N] ; Y: [N]
    pid_n = tl.program_id(0)

    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < N

    # v[s] = sum_k EMB[idx[s], k]
    acc = tl.zeros((BN,), dtype=tl.float32)
    for s0 in range(0, S, BS):
        offs_s = s0 + tl.arange(0, BS)
        mask_s = offs_s < S
        ii = tl.load(IDX + offs_s, mask=mask_s, other=0)
        v = tl.zeros((BS,), dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            mask_k = offs_k < K
            e_ptrs = EMB + ii[:, None] * K + offs_k[None, :]
            e = tl.load(e_ptrs, mask=mask_s[:, None] & mask_k[None, :], other=0.0)
            v += tl.sum(e, axis=1)
        v = tl.where(mask_s, v, 0.0)
        # out[n] += sum_s v[s] * W[n, s]
        w_ptrs = W + offs_n[:, None] * S + offs_s[None, :]
        w = tl.load(w_ptrs, mask=mask_n[:, None] & mask_s[None, :], other=0.0)
        acc += tl.sum(w * v[None, :], axis=1)

    b = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc = acc + b

    tl.store(Y + offs_n, acc.to(Y.dtype.element_ty), mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        # Linear: in_features=input_dim, out_features=hidden_dim
        self.linear_weight = nn.Parameter(torch.empty(hidden_dim, input_dim))
        self.linear_bias = nn.Parameter(torch.empty(hidden_dim))
        # Embedding table: [input_dim, embedding_dim]
        self.emb_table = nn.Parameter(torch.empty(input_dim, embedding_dim))

        nn.init.kaiming_uniform_(self.linear_weight, a=5 ** 0.5)
        bound = (1.0 / input_dim) ** 0.5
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

        idx32 = idx.reshape(-1).to(torch.int32).contiguous()
        out = torch.empty((N,), device=dev, dtype=self.linear_weight.dtype)

        BS = 16
        BN = 32
        BK = 32
        grid = (triton.cdiv(N, BN),)
        _embed_sum_gemm_kernel[grid](idx32, self.emb_table, self.linear_weight,
                                     self.linear_bias, out,
                                     S, N, K, BS=BS, BN=BN, BK=BK,
                                     num_warps=4)
        return out
