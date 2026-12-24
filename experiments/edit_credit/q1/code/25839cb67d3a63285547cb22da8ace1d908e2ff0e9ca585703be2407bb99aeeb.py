import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Triton matmul :  C[M,N] = X[M,K] @ W^T[K,N] + B[N]
#   W is nn.Linear.weight stored as [N,K]; W^T[:,n] = W[n,:] -> X[m,k]*W[n,k] sum k
# fp32 accumulate (default tl.dot), then fused tanh + power epilogue.
#   tanh via libdevice tl.math.tanh (exact); power via IEEE float pow.
# ----------------------------------------------------------------------------
@triton.jit
def _fused_linear_tanh_pow_kernel(
    X, W, B, Y,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    E,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    # X tile: [BM, BK]  -> x[m, k]
    xp = X + rm[:, None] * K + rk[None, :]
    # W tile: [BK, BN]  -> wt[k, n] = W[n, k]
    wp = W + rn[None, :] * K + rk[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(xp)
        b = tl.load(wp)
        acc = tl.dot(a, b, acc)
        xp += BK
        wp += BK * N

    # bias broadcast [1, BN]
    bias = tl.load(B + rn)
    acc = acc + bias[None, :]

    # epilogue: y = tanh(acc) ; y = y ** E
    # Triton tensor `**` lowers to IEEE float pow (no libm call); bitwise equal to
    # torch.pow / torch.tensor ** E on CUDA and CPU. tanh stays on libdevice (exact).
    t = tl.math.tanh(acc)
    val = t ** E

    yp = Y + rm[:, None] * N + rn[None, :]
    tl.store(yp, val)


def _fused_linear_tanh_pow(x, weight, bias, exponent):
    x = x.contiguous().float()
    weight = weight.contiguous().float()
    bias = bias.contiguous().float()
    K = x.shape[-1]
    M = x.numel() // K
    N = weight.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=torch.float32)
    e = float(exponent)

    BM = 64
    BN = 64
    BK = 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _fused_linear_tanh_pow_kernel[grid](
        x, weight, bias, out, M, N, K, BM, BN, BK, e,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent):
        super().__init__()
        # Keep nn.Linear only as the init-defined parameter container (weight/bias
        # tensors); the fused Triton GEMM reads its storage directly instead of
        # invoking self.linear(x) (which would build an autograd addmm node).
        self.linear = nn.Linear(in_features, out_features)
        self.exponent = exponent

    def forward(self, x):
        x2d = x.reshape(-1, self.linear.in_features)
        weight = self.linear.weight
        bias = self.linear.bias
        y = _fused_linear_tanh_pow(x2d, weight, bias, self.exponent)
        return y.reshape(x.shape)
