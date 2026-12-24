import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu(A, W, Bias, C, M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C[m, n] = relu(A[m, :] @ W[n, :].T + Bias[n])
    # A:(M,K) row-major, W:(N,K) row-major, Bias:(N,), C:(M,N) row-major
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(A + offs_m[:, None] * K + offs_k[None, :])
        w = tl.load(W + offs_n[:, None] * K + offs_k[None, :])
        acc = tl.dot(a, tl.trans(w), acc)
        offs_k += BK
    bias = tl.load(Bias + offs_n)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc)


@triton.jit
def _row_any_and(X, Out, N,
                 BN: tl.constexpr):
    # Out[m, n] = (any_j X[m, j] > 0) & (X[m, n] > 0)
    # X:(M,N) fp32 row-major, Out:(M,N) bool row-major
    pid_m = tl.program_id(0)
    base = X + pid_m * N
    obase = Out + pid_m * N
    pos_acc = tl.zeros((BN,), dtype=tl.int32)
    for s in range(0, N, BN):
        offs_n = s + tl.arange(0, BN)
        v = tl.load(base + offs_n)
        pos_acc = pos_acc + (v > 0.0).to(tl.int32)
    has = tl.max(pos_acc, 0)
    for s in range(0, N, BN):
        offs_n = s + tl.arange(0, BN)
        v = tl.load(base + offs_n)
        pos = (v > 0.0).to(tl.int32)
        res = tl.where(has > 0, pos, 0)
        tl.store(obase + offs_n, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        M, K = x.shape
        H = self.hidden_size
        x = x.contiguous().view(M, K)
        dev = x.device
        BM = 16
        BN = 16
        BK = 16
        # h = relu(fc1(x));  h:(M,H)
        h = torch.empty((M, H), dtype=x.dtype, device=dev)
        _gemm_relu[(triton.cdiv(M, BM), triton.cdiv(H, BN))](
            x, self.fc1.weight, self.fc1.bias, h, M, H, K,
            BM=BM, BN=BN, BK=BK)
        # x2 = relu(fc2(h));  x2:(M,H) fp32 (relu nonneg => relu==x2)
        x2 = torch.empty((M, H), dtype=x.dtype, device=dev)
        _gemm_relu[(triton.cdiv(M, BM), triton.cdiv(H, BN))](
            h, self.fc2.weight, self.fc2.bias, x2, M, H, H,
            BM=BM, BN=BN, BK=BK)
        out = torch.empty((M, H), dtype=torch.bool, device=dev)
        BN3 = triton.next_power_of_2(max(H, 16))
        _row_any_and[(M,)](x2, out, H, BN=BN3)
        return out
