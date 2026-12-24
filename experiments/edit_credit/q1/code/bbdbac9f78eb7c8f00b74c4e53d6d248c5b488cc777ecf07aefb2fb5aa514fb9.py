import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu(A, W, Bias, C, M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C[m, n] = relu(A[m, :] @ W[n, :].T + Bias[n])
    # A:(M,K) row-major, W:(N,K) row-major, Bias:(N,), C:(M,N) row-major.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mrow = offs_m < M
    nrow = offs_n < N
    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for k in range(0, tl.cdiv(K, BK)):
        kg = k * BK + offs_k
        kmask = kg < K
        a = tl.load(A + offs_m[:, None] * K + kg[None, :],
                    mask=mrow[:, None] & kmask[None, :], other=0.0)
        w = tl.load(W + offs_n[:, None] * K + kg[None, :],
                    mask=nrow[:, None] & kmask[None, :], other=0.0)
        acc = tl.dot(a, tl.trans(w), acc)
    bias = tl.load(Bias + offs_n, mask=nrow, other=0.0)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mrow[:, None] & nrow[None, :])


@triton.jit
def _any_and_probe(X, Out, M, N,
                   BM: tl.constexpr, BN: tl.constexpr):
    # X:(M,N) fp32 (== relu(x2)); Out:(M,N) bool.
    # Per program a row-block; cnt/pos loops over cols by BN (uniform), row-masked.
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mrow = offs_m < M
    nm = mrow[:, None]
    cnt = tl.zeros((BM, BN), dtype=tl.int32)
    for s in range(0, N, BN):
        on = s + offs_n
        v = tl.load(X + offs_m[:, None] * N + on[None, :],
                    mask=nm, other=0.0)
        cnt += (v > 0.0).to(tl.int32)
    anyrow = tl.max(cnt, 1)
    anyv = (anyrow > 0).to(tl.int32)
    for s in range(0, N, BN):
        on = s + offs_n
        v = tl.load(X + offs_m[:, None] * N + on[None, :],
                    mask=nm, other=0.0)
        pos = (v > 0.0).to(tl.int32)
        res = tl.where(anyv[:, None] > 0, pos, 0)
        tl.store(Out + offs_m[:, None] * N + on[None, :], res,
                 mask=nm)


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
        h = torch.empty((M, H), dtype=x.dtype, device=dev)
        _gemm_relu[(triton.cdiv(M, BM), triton.cdiv(H, BN))](
            x, self.fc1.weight, self.fc1.bias, h, M, H, K,
            BM=BM, BN=BN, BK=BK)
        x2 = torch.empty((M, H), dtype=x.dtype, device=dev)
        _gemm_relu[(triton.cdiv(M, BM), triton.cdiv(H, BN))](
            h, self.fc2.weight, self.fc2.bias, x2, M, H, H,
            BM=BM, BN=BN, BK=BK)
        out = torch.empty((M, H), dtype=torch.bool, device=dev)
        BM3 = 16
        BN3 = triton.next_power_of_2(max(H, 16))
        _any_and_probe[(triton.cdiv(M, BM3),)](
            x2, out, M, H, BM=BM3, BN=BN3)
        return out
