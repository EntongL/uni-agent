import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_kernel(X, OUT, M, K, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BK + tl.arange(0, BK)
    mask_m = offs_m < M
    idx = tl.load(X + offs_m, mask=mask_m, other=-1)
    for k in tl.static_range(K):
        val = (k == idx).to(tl.float32)
        tl.store(OUT + offs_m * K + k, val, mask=mask_m)


@triton.jit
def _gemm_relu_kernel(A, W, BIAS, OUT, M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    # W is [N, K] row-major (nn.Linear weight); y[m,n] = sum_k A[m,k]*W[n,k] + bias[n]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.static_range(K):
        a = tl.load(A + offs_m * K + k, mask=mask_m, other=0.0)
        w = tl.load(W + offs_n * K + k, mask=mask_n, other=0.0)
        acc += a[:, None] * w[None, :]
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
        BM1 = min(32, triton.next_power_of_2(M))
        _one_hot_kernel[(triton.cdiv(M, BM1),)](x, onehot, M, K, BK=BM1)

        out = torch.empty((M, N), dtype=torch.float32, device=dev)
        BM = min(64, triton.next_power_of_2(M))
        BN = min(64, triton.next_power_of_2(N))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_relu_kernel[grid](onehot, w, bias, out, M, N, K,
                                BM=BM, BN=BN)
        return out
