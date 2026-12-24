import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_sum_linear_kernel(IDX, EMB, W, B, Y,
                                 S, N, K,
                                 BN: tl.constexpr, BK: tl.constexpr):
    # Reference semantics:
    #   e = EMB[idx]                 # [S, K]
    #   v = e.sum(dim=1)             # [S]  (sum over the embedding dim per position)
    #   out = v @ W.T + b            # W: [N, S]  (linear in_features == S)
    # IDX: [S] int32 indices
    # EMB: [input_dim, K]
    # W:   [N, S] linear weight (row-major)
    # B:   [N]
    # Y:   [N]
    pid_n = tl.program_id(0)

    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    offs_s = tl.arange(0, BK)  # S <= BK
    mask_n = offs_n < N
    mask_k = offs_k < K
    mask_s = offs_s < S

    # v[s] = sum_k EMB[idx[s], k]
    idx = tl.load(IDX + offs_s, mask=mask_s, other=0)
    e_ptrs = EMB + idx[:, None] * K + offs_k[None, :]
    e = tl.load(e_ptrs, mask=mask_s[:, None] & mask_k[None, :], other=0.0)
    v = tl.sum(e, axis=1)  # [BK] (S active)

    # out[n] = sum_s v[s] * W[n, s]
    w_ptrs = W + offs_n[:, None] * S + offs_s[None, :]
    w = tl.load(w_ptrs, mask=mask_n[:, None] & mask_s[None, :], other=0.0)
    acc = tl.sum(v[None, :] * w, axis=1)

    b = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc = acc + b

    out_ptrs = Y + offs_n
    tl.store(out_ptrs, acc.to(Y.dtype.element_ty), mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        # Match reference parameter names/structure so the evaluator can
        # transfer the reference weights into this model.
        self.linear = nn.Linear(input_dim, hidden_dim)
        self.embedding = nn.Embedding(input_dim, embedding_dim)

    def forward(self, x):
        idx = x.contiguous()
        S = idx.shape[0]
        K = self.embedding_dim
        N = self.hidden_dim
        dev = idx.device

        idx32 = idx.to(torch.int32).contiguous()
        out = torch.empty((N,), device=dev, dtype=self.linear.weight.dtype)

        BN = 32
        BK = 32
        grid = (triton.cdiv(N, BN),)
        _embedding_sum_linear_kernel[grid](idx32, self.embedding.weight, self.linear.weight,
                                           self.linear.bias, out,
                                           S, N, K, BN=BN, BK=BK,
                                           num_warps=4)
        return out
