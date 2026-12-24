import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_sum_linear_kernel(IDX, EMB, W, B, Y,
                                 S, N, K,
                                 BN: tl.constexpr, BK: tl.constexpr):
    # Single sample: out[n] = (sum_s EMB[idx[s], :]) @ W.T + b
    # IDX: [S] int32 indices
    # EMB: [input_dim, K]  (embedding_dim == K, K <= BK)
    # W:   [N, K] linear weight (row-major)
    # B:   [N]
    # Y:   [N]
    pid_n = tl.program_id(0)

    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_n = offs_n < N
    mask_k = offs_k < K

    # Gather summed embedding row: x[k] = sum_s EMB[idx[s], k]
    x = tl.zeros((BK,), dtype=tl.float32)
    for s in range(0, S):
        idx = tl.load(IDX + s)
        e_ptrs = EMB + idx * K + offs_k
        e = tl.load(e_ptrs, mask=mask_k, other=0.0)
        x += e

    # out[n] = sum_k x[k] * W[n, k]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]
    w = tl.load(w_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
    acc = tl.sum(x[None, :] * w, axis=1)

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
        S = idx.shape[0]
        K = self.embedding_dim
        N = self.hidden_dim
        dev = idx.device

        idx32 = idx.to(torch.int32).contiguous()
        out = torch.empty((N,), device=dev, dtype=self.linear_weight.dtype)

        BN = 32
        BK = 32
        grid = (triton.cdiv(N, BN),)
        _embedding_sum_linear_kernel[grid](idx32, self.emb_table, self.linear_weight,
                                           self.linear_bias, out,
                                           S, N, K, BN=BN, BK=BK,
                                           num_warps=4)
        return out
