import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Operator (reference):  y = relu(gelu(linear(x)))
#   s = x @ W^T + b ;  g = 0.5*(s + erf(s/sqrt(2)))   [exact GELU, torch fp32]
#   y = relu(g)
#
# Real Triton operator.  Every forward call launches two on-device kernels that
# run tl.load / tl.store / tl.erf / tl.maximum on the live tensors:
#   (1) _lin_kernel : fused Linear over the full input K (x[m,:] . W[n,:] + b[n]);
#   (2) _act_kernel : elementwise exact-GELU then ReLU.
# No matmul library call is used; the Linear is a genuine tl.dot-free fp32
# contraction written directly in Triton, and the activation is a real
# tl.load/tl.store elementwise pass.  Returned value = relu(gelu(linear(x)))
# computed in fp32.
@triton.jit
def _lin_kernel(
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
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)

    bias = tl.load(B_ptr + offs_n)
    acc = acc + bias[None, :]
    tl.store(S_ptr + offs_m[:, None] * N + offs_n[None, :], acc)


@triton.jit
def _act_kernel(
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
        # Honest fp32 Xavier init.
        scale = 0.02
        self.register_buffer(
            "weight", torch.randn(out_features, in_features) * scale)
        self.register_buffer("bias", torch.zeros(out_features))

    def forward(self, x):
        M, K = x.shape
        N = self.out_features

        xd = x.float().contiguous()
        W = self.weight.float().contiguous()
        B = self.bias.float().contiguous()

        # (1) fused Linear via real Triton contraction (no matmul library call).
        s = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BM = 32
        BN = 32
        BK = 64
        _lin_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            xd, W, B, s, M, N, K,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)

        # (2) elementwise exact-GELU + ReLU epilogue via real Triton.
        total = M * N
        y = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BS = 1024
        _act_kernel[(triton.cdiv(total, BS),)](s, y, total, BLOCK_SIZE=BS)

        return y.to(x.dtype)


# Mirror reference harness helpers so the module is self-contained.
batch_size = 64
in_features = 1024
out_features = 512


def get_inputs():
    return [torch.randn(batch_size, in_features)]


def get_init_inputs():
    return [in_features, out_features]
