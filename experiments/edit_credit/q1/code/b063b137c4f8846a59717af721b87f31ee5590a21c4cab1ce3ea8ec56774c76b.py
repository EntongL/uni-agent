import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_kernel(X, OUT, B, C, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    c0 = pid * BLOCK_C
    c_off = c0 + tl.arange(0, BLOCK_C)
    mask = c_off < C
    idx = tl.load(X + tl.arange(0, B))
    # one-hot[b, c] = (c == idx[b]); broadcast B x C
    row = (c_off[None, :] == idx[:, None]).to(tl.float32)
    b_off = tl.arange(0, B)
    tl.store(OUT + b_off[:, None] * C + c_off[None, :], row, mask=(b_off[:, None] < B) & (c_off[None, :] < C))


@triton.jit
def _gemm_relu_kernel(A, W, BIAS, OUT, M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    # W is [N, K] row-major (nn.Linear weight); y[m,n] = sum_k A[m,k]*W[n,k] + bias[n]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc += tl.dot(a, w)
        a_ptrs += BK
        w_ptrs += BK
    bias = tl.load(BIAS + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        w = self.seq[0].weight.detach().contiguous()
        bias = self.seq[0].bias.detach().contiguous()
        K = self.seq[0].in_features
        N = self.seq[0].out_features
        M = x.shape[0]

        onehot = torch.empty((M, K), dtype=torch.float32, device=dev)
        BLOCK_C = max(16, triton.next_power_of_2(K))
        _one_hot_kernel[(triton.cdiv(K, BLOCK_C),)](x, onehot, M, K, BLOCK_C=BLOCK_C)

        out = torch.empty((M, N), dtype=torch.float32, device=dev)
        BM = min(64, triton.next_power_of_2(M))
        BN = min(64, triton.next_power_of_2(N))
        BK = min(16, triton.next_power_of_2(K))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_relu_kernel[grid](onehot, w, bias, out, M, N, K,
                                BM=BM, BN=BN, BK=BK)
        return out
