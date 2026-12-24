import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator math (GEMM + ReLU + Softmax + Hardtanh) implemented in Triton.
#
#   fc1  :  h1 = max(0, x @ W1^T + b1)      (M,K) x (H,K)^T -> (M,H)
#   softmax over hidden axis (dim=1)
#   hardtanh : clamp to [-1, 1]
#   fc2  :  out = h @ W2^T + b2             (M,H) x (C,H)^T -> (M,C)
#
# All arithmetic is done in float32.  The linear layers use a standard
# block-tiled Triton GEMM (tl.dot) so the operator computation stays in
# Triton; softmax and hardtanh are dedicated Triton kernels.
# ---------------------------------------------------------------------------

@triton.jit
def _linear_relu_kernel(A, B, bias, C,
                        M, K: tl.constexpr, N: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C[m, n] = max(0, sum_k A[m, k] * B[n, k] + bias[n])
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    a_ptrs = A + offs_m[:, None] * K + tl.arange(0, BK)[None, :]
    b_ptrs = B + offs_n[:, None] * K + tl.arange(0, BK)[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
        b = tl.load(b_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
        acc += tl.dot(a, tl.trans(b))
        a_ptrs += BK
        b_ptrs += BK

    bvec = tl.load(bias + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + bvec[None, :]
    acc = tl.maximum(acc, 0.0)
    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _linear_kernel(A, B, bias, C,
                   M, K: tl.constexpr, N: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C[m, n] = sum_k A[m, k] * B[n, k] + bias[n]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    a_ptrs = A + offs_m[:, None] * K + tl.arange(0, BK)[None, :]
    b_ptrs = B + offs_n[:, None] * K + tl.arange(0, BK)[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
        b = tl.load(b_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
        acc += tl.dot(a, tl.trans(b))
        a_ptrs += BK
        b_ptrs += BK

    bvec = tl.load(bias + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + bvec[None, :]
    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _softmax_kernel(X, OUT,
                    N: tl.constexpr,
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
    # clamped elementwise: clamp(x, -1, 1)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    tl.store(OUT + offs, x, mask=mask)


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
        dev = x.device

        w1 = self.fc1.weight          # (H, K)
        b1 = self.fc1.bias            # (H,)
        w2 = self.fc2.weight          # (C, H)
        b2 = self.fc2.bias            # (C,)

        # fc1 + relu
        h1 = torch.empty((M, H), dtype=torch.float32, device=dev)
        BM1, BN1, BK1 = 16, 64, 64
        grid1 = (triton.cdiv(M, BM1), triton.cdiv(H, BN1))
        _linear_relu_kernel[grid1](x, w1, b1, h1, M, K, H,
                                   BM=BM1, BN=BN1, BK=BK1)

        # softmax over hidden
        h2 = torch.empty((M, H), dtype=torch.float32, device=dev)
        BLOCK_N = triton.next_power_of_2(H)
        _softmax_kernel[(M,)](h1, h2, H, BLOCK_N=BLOCK_N)

        # hardtanh
        h3 = torch.empty((M, H), dtype=torch.float32, device=dev)
        numel = M * H
        _hardtanh_kernel[(triton.cdiv(numel, 256),)](h2, h3, numel, BLOCK=256)

        # fc2
        out = torch.empty((M, C), dtype=torch.float32, device=dev)
        BM2, BN2, BK2 = 16, 16, 64
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(C, BN2))
        _linear_kernel[grid2](h3, w2, b2, out, M, H, C,
                              BM=BM2, BN=BN2, BK=BK2)

        return [out]
