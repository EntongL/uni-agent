import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Linear + GELU + ReLU computed as real Triton kernels (fp32).
#
#   y = relu(gelu(x @ W^T + b))
#     = max(0, 0.5 * (s + erf(s / sqrt(2))))   where s = x @ W^T + b
#
# Kernel 1 (matmul + bias):  s[m, n] = bias[n] + sum_k x[m, k] * W[n, k].
#   The bias broadcast is added on the *outside* of the fp32 tl.dot reduction,
#   matching F.linear's cuBLAS GEMM bias-epilogue order, so the linear output
#   stays as close to the reference nn.Linear as possible.
#   Weights are fp32 (== F.linear on fp32 inputs), avoiding a dtype-mismatch
#   against the fp32 reference; only the final store casts back to x.dtype.
# Kernel 2 (activation):  elementwise exact erf-GELU then ReLU via tl.maximum.
@triton.jit
def _linear_bias_kernel(
    X_ptr, W_ptr, B_ptr, S_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in tl.range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        a = tl.load(X_ptr + offs_m[:, None] * K + offs_k[None, :])
        b = tl.load(W_ptr + offs_n[:, None] * K + offs_k[None, :])
        acc += tl.dot(a, tl.trans(b))

    bias = tl.load(B_ptr + offs_n)
    acc = acc + bias[None, :]
    tl.store(S_ptr + offs_m[:, None] * N + offs_n[None, :], acc)


@triton.jit
def _gelu_relu_kernel(
    S_ptr, Y_ptr,
    total,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    s = tl.load(S_ptr + offs, mask=mask)
    sqrt2 = tl.full((), 1.4142135623730951, tl.float32)
    g = 0.5 * (s + tl.erf(s / sqrt2))
    y = tl.maximum(g, 0.0)
    tl.store(Y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight", torch.randn(out_features, in_features) * 0.02)
        self.register_buffer("bias", torch.zeros(out_features))

    def forward(self, x):
        M, K = x.shape
        N = self.out_features

        x2 = x.float().contiguous()
        W2 = self.weight.float().contiguous()
        B2 = self.bias.float().contiguous()

        s = torch.empty((M, N), dtype=torch.float32, device=x2.device)
        BM = 64
        BN = 64
        BK = 64
        _linear_bias_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x2, W2, B2, s, M, N, K,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)

        total = M * N
        y32 = torch.empty_like(s)
        BS = 1024
        _gelu_relu_kernel[(triton.cdiv(total, BS),)](s, y32, total, BLOCK_SIZE=BS)

        return y32.to(x.dtype)


# Mirror reference harness helpers so the module is self-contained.
batch_size = 64
in_features = 1024
out_features = 512


def get_inputs():
    return [torch.randn(batch_size, in_features)]


def get_init_inputs():
    return [in_features, out_features]
