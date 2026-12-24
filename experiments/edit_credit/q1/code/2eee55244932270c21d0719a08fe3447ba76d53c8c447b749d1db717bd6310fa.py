import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_gemm_kernel(
    X, W, B, C,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _k in range(0, K, BK):
        a = tl.load(x_ptrs)
        a = tl.minimum(tl.maximum(a, 0.0), 1.0)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n)
    acc = acc + bias[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        lin = nn.Linear(in_features, out_features)
        self.weight = lin.weight
        self.bias = lin.bias

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        x = x.contiguous()
        w = self.weight.contiguous()
        b = self.bias.contiguous()
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 64
        BN = 64
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _hardtanh_gemm_kernel[grid](
            x, w, b, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
