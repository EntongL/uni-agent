import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_linear_kernel(
    X_ptr, W_ptr, Bias_ptr, C_ptr,
    M, N, K,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=C_ptr.dtype.element_ty)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        a_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
        # W has shape (N, K), contiguous: W[n, k] at n*K + k
        w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]
        a = tl.load(a_ptrs)
        w = tl.load(w_ptrs)
        # double hardtanh: default [-1,1] then [0,1] -> net clip to [0,1]
        a = tl.maximum(tl.minimum(a, 1.0), 0.0)
        acc = tl.dot(a, w, acc)

    if HAS_BIAS:
        bias = tl.load(Bias_ptr + offs_n)
        acc = acc + bias[None, :]

    c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        weight = self.linear.weight
        bias = self.linear.bias

        x = x.contiguous()
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 128
        BN = 128
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _hardtanh_linear_kernel[grid](
            x, weight, bias, out,
            M, N, K,
            HAS_BIAS=bias is not None,
            BM=BM, BN=BN, BK=BK,
        )
        return out
