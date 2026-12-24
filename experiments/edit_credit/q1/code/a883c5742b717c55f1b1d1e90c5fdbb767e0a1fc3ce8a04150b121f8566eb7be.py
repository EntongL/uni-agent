import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(Xp, Wp, Bp, Op,
                  N, K,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = Xp + offs_m[:, None] * K + offs_k[None, :]
    # W is stored row-major with shape (N, K): W[j, k]. We need W^T[k, j] = W[j, k].
    w_ptrs = Wp + offs_n[None, :] * K + offs_k[:, None]

    mask_m = offs_m < N
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=Xp.dtype.element_ty)
    for _ in range(0, K, BK):
        xk = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        wk = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc = tl.dot(xk, wk, acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(Bp + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]

    # SiLU: x * sigmoid(x)
    z = tl.sigmoid(acc)
    y = acc * z
    # expm1(y)
    y = tl.exp(y) - 1.0

    out_ptrs = Op + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, y, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        W = self.linear.weight
        b = self.linear.bias
        N = self.in_features
        K = self.in_features
        out = torch.empty_like(x)
        BM = min(128, N)
        BN = min(128, N)
        BK = min(32, K)
        grid = (triton.cdiv(N, BM), triton.cdiv(N, BN))
        _fused_kernel[grid](x, W, b, out, N, K, BM=BM, BN=BN, BK=BK)
        return out
