import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_expm1_gemm(
    X, W, B, OUT,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, tl.trans(b))
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(B + offs_n)
    z = acc + bias[None, :]
    z = z / (1.0 + tl.exp(-z))  # silu
    z = tl.exp(z) - 1.0          # expm1

    o_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(o_ptrs, z)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        w = torch.empty(in_features, in_features, dtype=torch.float32)
        b = torch.empty(in_features, dtype=torch.float32)
        with torch.no_grad():
            nn.init.kaiming_uniform_(w, a=5 ** 0.5)
            bound = 1.0 / (in_features ** 0.5)
            nn.init.uniform_(b, -bound, bound)
        self.register_buffer("weight", w)
        self.register_buffer("bias", b)

    def forward(self, x):
        M, K = x.shape
        N = self.in_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 16
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _silu_expm1_gemm[grid](x, self.weight, self.bias, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
