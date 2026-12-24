import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _onehot_gemm_relu_kernel(idx, W, bias, C,
                             M, N, K,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    # Build the one-hot matrix A (M x K) on the fly inside the K-loop:
    # A[m, k] = 1.0 if idx[m] == k else 0.0.
    a_idx = tl.load(idx + offs_m, mask=mask_m, other=0)  # (BM,) int64

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        k_off = _ + offs_k
        a = (a_idx[:, None] == k_off[None, :]).to(tl.float32)
        a = tl.where(mask_m[:, None] & mask_k[None, :], a, 0.0)
        b = tl.load(W + k_off[:, None] * N + offs_n[None, :],
                    mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)

    bias_val = tl.load(bias + offs_n, mask=mask_n, other=0.0)
    acc += bias_val[None, :]
    c = tl.maximum(acc, 0.0)

    Cp = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(Cp, c, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = int(classes)
        self.embedding_dim = int(embedding_dim)
        lin = nn.Linear(self.classes, self.embedding_dim)
        self.weight = lin.weight
        self.bias = lin.bias

    def forward(self, x):
        x = x.reshape(-1)
        M = x.numel()
        N = self.embedding_dim
        K = self.classes
        C = torch.empty((M, N), dtype=torch.float32, device=x.device)
        _onehot_gemm_relu_kernel[(triton.cdiv(M, 16), triton.cdiv(N, 16))](
            x, self.weight, self.bias, C, M, N, K,
            BM=16, BN=16, BK=16)
        return C
