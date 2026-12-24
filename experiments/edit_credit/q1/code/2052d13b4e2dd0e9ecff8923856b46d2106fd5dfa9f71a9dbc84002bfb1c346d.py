import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels  (all math done in float32)
# ---------------------------------------------------------------------------
@triton.jit
def _gemm_relu_kernel(A, B, bias, C,
                      M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C[m, n] = max(0, sum_k A[m, k] * B[n, k] + bias[n])
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(A + offs_m[:, None] * K + (offs_k[None, :] + _k),
                    other=0.0).to(tl.float32)
        b = tl.load(B + offs_n[None, :] * K + (offs_k[:, None] + _k),
                    other=0.0).to(tl.float32)
        acc += tl.dot(a, b)
    bvec = tl.load(bias + offs_n).to(tl.float32)
    acc = acc + bvec[None, :]
    acc = tl.maximum(acc, 0.0)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc)


@triton.jit
def _softmax_kernel(X, OUT,
                    N,
                    BLOCK_N: tl.constexpr):
    # row-wise softmax over the N (hidden) axis
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf')).to(tl.float32)
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    tl.store(OUT + row * N + offs, e / s, mask=mask)


@triton.jit
def _hardtanh_kernel(X, OUT, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    tl.store(OUT + offs, x, mask=mask)


@triton.jit
def _gemm_kernel(A, B, bias, C,
                 M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C[m, n] = sum_k A[m, k] * B[n, k] + bias[n]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(A + offs_m[:, None] * K + (offs_k[None, :] + _k),
                    other=0.0).to(tl.float32)
        b = tl.load(B + offs_n[None, :] * K + (offs_k[:, None] + _k),
                    other=0.0).to(tl.float32)
        acc += tl.dot(a, b)
    bvec = tl.load(bias + offs_n).to(tl.float32)
    acc = acc + bvec[None, :]
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, x):
        M, K = x.shape
        H = self.hidden_size
        C = self.num_classes

        w1 = self.fc1.weight          # (H, K)
        b1 = self.fc1.bias            # (H,)
        w2 = self.fc2.weight          # (C, H)
        b2 = self.fc2.bias            # (C,)

        h1 = torch.empty((M, H), dtype=torch.float32, device=x.device)
        grid1 = (triton.cdiv(M, 16), triton.cdiv(H, 64))
        _gemm_relu_kernel[grid1](x, w1, b1, h1, M, H, K,
                                 BM=16, BN=64, BK=32)

        h2 = torch.empty((M, H), dtype=torch.float32, device=x.device)
        BLOCK_N = triton.next_power_of_2(H)
        _softmax_kernel[(M,)](h1, h2, H, BLOCK_N=BLOCK_N)

        h3 = torch.empty((M, H), dtype=torch.float32, device=x.device)
        numel = M * H
        _hardtanh_kernel[(triton.cdiv(numel, 256),)](h2, h3, numel, BLOCK=256)

        out = torch.empty((M, C), dtype=torch.float32, device=x.device)
        grid2 = (triton.cdiv(M, 16), triton.cdiv(C, 16))
        _gemm_kernel[grid2](h3, w2, b2, out, M, C, H,
                            BM=16, BN=16, BK=32)
        return out
