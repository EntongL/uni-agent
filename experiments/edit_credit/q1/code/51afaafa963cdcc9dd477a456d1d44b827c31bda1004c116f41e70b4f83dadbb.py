import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel 1: fused GEMM + bias + ReLU   out[m,n] = relu(x[m,:] @ W1^T + b1[n])
# X is row-major [M,K]; W is the nn.Linear weight [N,K] (row-major); out [M,N].
# All three dot tiles are 64x64x64 to satisfy the NPU/CANN tl.dot minimums.
# ---------------------------------------------------------------------------
@triton.jit
def _mm_relu_gemm(X, W, B, OUT,
                  M, N, K,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in range(0, K, BK):
        offs_k = kk + tl.arange(0, BK)
        a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
        w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
        w = tl.load(w_ptrs, mask=(offs_n[:, None] < N) & (offs_k[None, :] < K), other=0.0)
        acc += tl.dot(a, tl.trans(w))

    b_ptrs = B + offs_n
    b = tl.load(b_ptrs, mask=(offs_n < N), other=0.0)
    acc += b[None, :]
    acc = tl.maximum(acc, 0.0)
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


# ---------------------------------------------------------------------------
# Kernel 2: row-wise any(x > 0)   out[m] = any_n(x[m,n] > 0)
# ---------------------------------------------------------------------------
@triton.jit
def _row_any_pos(X, OUT, M, N, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m
    anypos = 0
    for kk in range(0, N, BN):
        offs_n = kk + tl.arange(0, BN)
        x_ptrs = X + offs_m * N + offs_n
        xv = tl.load(x_ptrs, mask=(offs_n < N), other=0.0)
        anypos |= tl.max((xv > 0).to(tl.int32))
    out_ptrs = OUT + offs_m
    tl.store(out_ptrs, anypos.to(tl.int32))


# ---------------------------------------------------------------------------
# Kernel 3: final  out[m,n] = anypos[m] & (x[m,n] > 0)
# ---------------------------------------------------------------------------
@triton.jit
def _final_and(X, ANYPOS, OUT, M, N, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m
    a = tl.load(ANYPOS + offs_m)
    a_bool = a != 0
    for kk in range(0, N, BN):
        offs_n = kk + tl.arange(0, BN)
        x_ptrs = X + offs_m * N + offs_n
        xv = tl.load(x_ptrs, mask=(offs_n < N), other=0.0)
        pos = xv > 0
        res = tl.where(a_bool, pos, False)
        out_ptrs = OUT + offs_m * N + offs_n
        tl.store(out_ptrs, res, mask=(offs_n < N))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        H = self.fc1.out_features

        W1 = self.fc1.weight            # [H, K]
        b1 = self.fc1.bias              # [H]
        W2 = self.fc2.weight            # [H, H]
        b2 = self.fc2.bias              # [H]

        dev = x.device

        t1 = torch.empty((M, H), device=dev, dtype=torch.float32)
        t2 = torch.empty((M, H), device=dev, dtype=torch.float32)
        anypos = torch.empty((M,), device=dev, dtype=torch.int32)
        out = torch.empty((M, H), device=dev, dtype=torch.bool)

        BM = 64
        BN = 64
        BK = 64
        BN_ANY = 256
        BN_FINAL = 256

        grid1 = (triton.cdiv(M, BM), triton.cdiv(H, BN))
        _mm_relu_gemm[grid1](x, W1, b1, t1, M, H, K,
                             BM=BM, BN=BN, BK=BK)

        grid2 = (triton.cdiv(M, BM), triton.cdiv(H, BN))
        _mm_relu_gemm[grid2](t1, W2, b2, t2, M, H, H,
                             BM=BM, BN=BN, BK=BK)

        _row_any_pos[(M,)](t2, anypos, M, H, BN=BN_ANY)

        _final_and[(M,)](t2, anypos, out, M, H, BN=BN_FINAL)

        return out


def get_inputs():
    input_size = 100
    hidden_size = 50
    batch_size = 64
    return [torch.randn(batch_size, input_size)]


def get_init_inputs():
    return [100, 50]
