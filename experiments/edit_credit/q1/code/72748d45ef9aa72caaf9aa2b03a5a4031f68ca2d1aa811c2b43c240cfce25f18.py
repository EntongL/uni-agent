import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels  (all math done in float32)
#
# The GEMMs use a pure outer-product reduction over the full K axis
# (tl.sum over a (BM, N, K) tile) rather than tl.dot, which is the portable
# path on this backend.
# ---------------------------------------------------------------------------
@triton.jit
def _gemm_relu_kernel(A, B, bias, C,
                      M,
                      N: tl.constexpr, K: tl.constexpr,
                      BM: tl.constexpr):
    # C[m, n] = max(0, sum_k A[m, k] * B[n, k] + bias[n])
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * N + tl.arange(0, N)
    offs_k = tl.arange(0, K)
    m_mask = offs_m < M
    a = tl.load(A + offs_m[:, None] * K + offs_k[None, :],
                mask=m_mask[:, None], other=0.0).to(tl.float32)   # (BM, K)
    b = tl.load(B + offs_n[:, None] * K + offs_k[None, :]).to(tl.float32)  # (N, K)
    acc = tl.sum(a[:, None, :] * b[None, :, :], axis=2)                    # (BM, N)
    bvec = tl.load(bias + offs_n).to(tl.float32)
    acc = acc + bvec[None, :]
    acc = tl.maximum(acc, 0.0)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc, mask=m_mask[:, None])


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
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    tl.store(OUT + offs, x, mask=mask)


@triton.jit
def _gemm_kernel(A, B, bias, C,
                 M,
                 N: tl.constexpr, K: tl.constexpr,
                 BM: tl.constexpr):
    # C[m, n] = sum_k A[m, k] * B[n, k] + bias[n]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * N + tl.arange(0, N)
    offs_k = tl.arange(0, K)
    m_mask = offs_m < M
    a = tl.load(A + offs_m[:, None] * K + offs_k[None, :],
                mask=m_mask[:, None], other=0.0).to(tl.float32)   # (BM, K)
    b = tl.load(B + offs_n[:, None] * K + offs_k[None, :]).to(tl.float32)  # (N, K)
    acc = tl.sum(a[:, None, :] * b[None, :, :], axis=2)                    # (BM, N)
    bvec = tl.load(bias + offs_n).to(tl.float32)
    acc = acc + bvec[None, :]
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc, mask=m_mask[:, None])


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
        grid1 = (triton.cdiv(M, 16), triton.cdiv(H, 16))
        _gemm_relu_kernel[grid1](x, w1, b1, h1, M, H, K, BM=16)

        h2 = torch.empty((M, H), dtype=torch.float32, device=x.device)
        BLOCK_N = triton.next_power_of_2(H)
        _softmax_kernel[(M,)](h1, h2, H, BLOCK_N=BLOCK_N)

        h3 = torch.empty((M, H), dtype=torch.float32, device=x.device)
        numel = M * H
        _hardtanh_kernel[(triton.cdiv(numel, 256),)](h2, h3, numel, BLOCK=256)

        out = torch.empty((M, C), dtype=torch.float32, device=x.device)
        grid2 = (triton.cdiv(M, 16), triton.cdiv(C, 16))
        _gemm_kernel[grid2](h3, w2, b2, out, M, C, H, BM=16)
        return out
