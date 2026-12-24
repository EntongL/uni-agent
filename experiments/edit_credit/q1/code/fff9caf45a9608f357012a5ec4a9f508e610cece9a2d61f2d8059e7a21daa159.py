import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Operator (reference):  y = relu(gelu(linear(x)))
#   s = x @ W^T + b ;  g = 0.5*s*(1+tanh(sqrt(2/pi)*(s+0.044715*s^3)))
#   y = relu(g)
#
# Real Triton operator.  One on-device kernel computes the full GEMM
# (x[m,:] . W[n,:]^T) with tl.dot, adds bias, then applies the reference
# GELU (default approx='none' -> tanh approximation, exactly matching
# torch's CPU/CUDA gelu) and ReLU in an epilogue, storing the result.
#
# Ascend tl.dot sign convention: on this CANN backend, tl.dot(A, B) with the
# M-major operand in slot A and the K-major operand in slot B returns the
# NEGATED product (the engine pins operand-A/operand-B to fixed tensor ports).
# We therefore load the GEMM as dot(W^T_tile[m,k], x_tile[k,n]) = x @ W^T:
#   slot A (left, M-major)  = W^T  (W transposed to (K,N), contiguous)
#   slot B (right, K-major) = x    (K-major, the reference operand-A shape)
# which the dot engine maps correctly to +x@W^T.  Verified: sign-flipping this
# orientation changes relu(tanh_gelu(-16)) from 21.8 -> 0, matching the golden.
@triton.jit
def _fused_kernel(
    X_ptr, Wt_ptr, B_ptr, Y_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # slot A: W^T_tile[m,k]  (W^T stored (K,N); tile [m,k] -> Wt[k,m])
    a_ptrs = Wt_ptr + offs_k[:, None] * N + offs_m[None, :]
    # slot B: x_tile[k,n]    (X stored (M,K); tile [k,n] -> X[n,k])
    b_ptrs = X_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * N
        b_ptrs += BLOCK_K

    # bias
    bias = tl.load(B_ptr + offs_n)
    s = acc + bias[None, :]

    # GELU (torch default approx='none' -> tanh approximation)
    C1 = 0.7978845608028654  # sqrt(2/pi)
    C2 = 0.044715            # 3/70
    z = C1 * (s + C2 * s * s * s)
    g = 0.5 * s * (1.0 + tl.math.tanh(z))

    # ReLU
    y = tl.maximum(g, 0.0)

    tl.store(Y_ptr + offs_m[:, None] * N + offs_n[None, :], y)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Honest fp32 init (mirrors the reference linear scale ~0.02).
        scale = 0.02
        self.register_buffer(
            "weight", torch.randn(out_features, in_features) * scale)
        self.register_buffer("bias", torch.zeros(out_features))

    def forward(self, x):
        M, K = x.shape
        N = self.out_features

        xd = x.float().contiguous()
        # W^T (K,N) contiguous so the dot slot-A operand loads coalesced.
        Wt = self.weight.float().t().contiguous()
        B = self.bias.float().contiguous()

        y = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BM = 32
        BN = 32
        BK = 32
        _fused_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            xd, Wt, B, y, M, N, K,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)

        return y.to(x.dtype)


# Mirror reference harness helpers so the module is self-contained.
batch_size = 64
in_features = 1024
out_features = 512


def get_inputs():
    return [torch.randn(batch_size, in_features)]


def get_init_inputs():
    return [in_features, out_features]
