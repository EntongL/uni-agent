import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_linear_relu_softplus_kernel(
    X, W, B, OUT,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # F.linear: y[m,n] = sum_k X[m,k] * W[n,k]  ==  x2d @ W.T
    #   X row-major (M,K): a = X[offs_m, offs_k]
    #      a[m_idx, k_idx] at offset m_idx*K + k_idx             -> (BM, BK)
    #   W row-major (N,K): b[k_idx, n_idx] = W[n_idx, k_idx]
    #      b[k_idx, n_idx] at offset n_idx*K + k_idx             -> (BK, BN)
    #   z = a @ b + bias[None, :]                                -> (BM, BN)
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, b)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n)
    acc = acc + bias[None, :]

    # maximum(acc, 0) -> ReLU
    acc = tl.maximum(acc, tl.zeros_like(acc))

    # softplus beta=1, threshold=20, numerically stable for acc >= 0:
    #   log(1 + exp(acc)) = acc + log(1 + exp(-acc))
    acc = acc + tl.log(1.0 + tl.exp(-acc))

    o_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(o_ptrs, acc)


def _cap_pow2(v, cap):
    # Clamp the next power of two up to `cap` using a plain comparison.
    p = triton.next_power_of_2(v)
    return cap if p > cap else p


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear1 = nn.Linear(in_features, 512)
        self.softplus = nn.Softplus()

    def forward(self, x):
        weight = self.linear1.weight
        bias = self.linear1.bias
        K = weight.shape[1]
        N = weight.shape[0]
        M = x.shape[0]

        x2d = x.reshape(M, K)
        out = torch.empty((M, N), device=x.device, dtype=x2d.dtype)

        BM = _cap_pow2(M, 64)
        BN = _cap_pow2(N, 64)
        BK = _cap_pow2(K, 32)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_linear_relu_softplus_kernel[grid](
            x2d, weight, bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
