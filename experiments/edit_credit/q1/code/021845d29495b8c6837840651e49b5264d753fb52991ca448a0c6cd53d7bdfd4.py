import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _one_hot_kernel(X, O, C: tl.constexpr, B: tl.constexpr):
    # O[b, c] = 1.0 if x[b] == c else 0.0   (F.one_hot, float32)
    c = tl.arange(0, C)
    b = tl.arange(0, B)
    x = tl.load(X + b)
    val = (c[None, :] == x[:, None]).to(tl.float32)
    tl.store(O + b[:, None] * C + c[None, :], val)


@triton.jit
def _linear_relu_kernel(A, W, BIAS, O, M, K: tl.constexpr, N: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # O[b, n] = ReLU( sum_c onehot[b,c]*W[n,c] + BIAS[n] )
    # FP64 accumulation: the one-hot GEMV reduces to a single weight-row sum; FP64
    # removes FP32 ULP flips at the ReLU hard kink (0.0 vs tiny-neg).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K
    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_k[:, None] * N + offs_n[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float64)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float64)
        w = tl.load(w_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0).to(tl.float64)
        acc += tl.dot(a, w, out_dtype=tl.float64)
        a_ptrs += BK
        w_ptrs += BK * N
    bias = tl.load(BIAS + offs_n, mask=mask_n, other=0.0).to(tl.float64)
    acc += bias[None, :]
    acc = tl.maximum(acc, tl.zeros((BM, BN), dtype=tl.float64))
    o_ptrs = O + offs_m[:, None] * N + offs_n[None, :]
    tl.store(o_ptrs, acc.to(tl.float32), mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.lin = nn.Linear(classes, embedding_dim)
        self.act = nn.ReLU()

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        C = self.classes
        N = self.embedding_dim
        one = torch.empty((B, C), device=x.device, dtype=torch.float32)
        _one_hot_kernel[(1,)](x, one, C=C, B=B)
        out = torch.empty((B, N), device=x.device, dtype=torch.float32)
        BM = 32
        BN = 64
        BK = 16
        grid = (triton.cdiv(B, BM), triton.cdiv(N, BN))
        _linear_relu_kernel[grid](one, self.lin.weight, self.lin.bias, out, B,
                                  K=C, N=N, BM=BM, BN=BN, BK=BK)
        return out


def get_inputs():
    batch_size = 32
    classes = 10
    return [torch.randint(0, classes, (batch_size,))]


def get_init_inputs():
    return [10, 512]
