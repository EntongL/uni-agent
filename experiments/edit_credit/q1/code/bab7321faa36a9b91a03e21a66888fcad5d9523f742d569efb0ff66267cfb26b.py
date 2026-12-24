import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu(A, W, Bias, C, M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C[m, n] = relu(A[m, :] @ W[n, :].T + Bias[n])
    # A:(M,K) row-major, W:(N,K) row-major, Bias:(N,), C:(M,N) row-major.
    # Inner K loop is exactly K/BK uniform steps (K divisible by BK).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mrow = offs_m < M
    nrow = offs_n < N
    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(A + offs_m[:, None] * K + offs_k[None, :],
                    mask=mrow[:, None], other=0.0)
        w = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                    mask=nrow[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(w), acc)
        offs_k += BK
    bias = tl.load(Bias + offs_n, mask=nrow, other=0.0)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mrow[:, None] & nrow[None, :])


@triton.jit
def _row_any_and(X, Out, M, N,
                 BM: tl.constexpr, BN: tl.constexpr):
    # Out[m, n] = (any_j X[m, j] > 0) & (X[m, n] > 0)
    # X:(M,N) fp32 row-major, Out:(M,N) int8 row-major (0/1).
    # cnt loop = ceil(M/BM)*BN (uniform integer); pos loop = N/BN (uniform).
    # Both masked by offs_m<M and offs_n<N.
    pid = tl.program_id(0)
    row0 = pid * BM
    offs_m = row0 + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mrow = offs_m < M
    nm = mrow[:, None]
    cnt = tl.zeros((BM, BN), dtype=tl.int32)
    for j in range(0, (pid + 1) * BM, BN):
        offs_nj = j + offs_n
        nmask = nm & (offs_nj < N)[None, :]
        v = tl.load(X + offs_m[:, None] * N + offs_nj[None, :],
                    mask=nmask, other=0.0)
        cnt += tl.where(nmask, (v > 0.0).to(tl.int32), 0)
    anyrow = tl.max(cnt, 1)
    anyv = (anyrow > 0).to(tl.int32)
    for j in range(0, N, BN):
        offs_nj = j + offs_n
        nmask = nm & (offs_nj < N)[None, :]
        v = tl.load(X + offs_m[:, None] * N + offs_nj[None, :],
                    mask=nmask, other=0.0)
        pos = tl.where(nmask, (v > 0.0).to(tl.int32), 0)
        res = pos * anyv[:, None]
        tl.store(Out + offs_m[:, None] * N + offs_nj[None, :], res,
                 mask=nmask)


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
        # h = relu(fc1(x))  (M,H)
        h = torch.empty((M, H), dtype=x.dtype, device=dev)
        _gemm_relu[(triton.cdiv(M, BM), triton.cdiv(H, BN))](
            x, self.fc1.weight, self.fc1.bias, h, M, H, K,
            BM=BM, BN=BN, BK=BK)
        # x2 = relu(fc2(h))  (M,H) fp32  (relu nonneg => relu(x2)==x2)
        x2 = torch.empty((M, H), dtype=x.dtype, device=dev)
        _gemm_relu[(triton.cdiv(M, BM), triton.cdiv(H, BN))](
            h, self.fc2.weight, self.fc2.bias, x2, M, H, H,
            BM=BM, BN=BN, BK=BK)
        # out[m,n] = (any_j x2[m,j]>0) & (x2[m,n]>0)   (relu(x2)==x2)
        out = torch.empty((M, H), dtype=torch.int8, device=dev)
        BM3 = 16
        BN3 = triton.next_power_of_2(max(H, 16))
        _row_any_and[(triton.cdiv(M, BM3),)](
            x2, out, M, H, BM=BM3, BN=BN3)
        return out
