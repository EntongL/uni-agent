import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_silu_linear_expm1(X, W, B, OUT, M, N, K,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    z = acc + bias[None, :]

    sig = tl.sigmoid(z)
    s = z * sig
    e = tl.exp(s) - 1.0

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, e, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.in_features
        w = self.linear.weight
        b = self.linear.bias

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 64 if M >= 64 else 16
        BN = 64 if N >= 64 else 16
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_silu_linear_expm1[grid](x, w, b, y, M, N, K, BM=BM, BN=BN, BK=BK)
        return y
