import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_gemm_glu_kernel(X, W, B, OUT, M, K,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    x_ptrs = X + offs_m[:, None] + offs_k[None, :]
    w_ptrs = W + offs_k[:, None] * (2 * K) + pid_n * BN + tl.arange(0, BN)[None, :]
    acc_a = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    acc_b = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        x = tl.load(x_ptrs)
        s = tl.sin(x)
        w_a = tl.load(w_ptrs)
        w_b = tl.load(w_ptrs + K)
        acc_a += tl.dot(s, w_a)
        acc_b += tl.dot(s, w_b)
        x_ptrs += BK
        w_ptrs += BK * (2 * K)
    bias_a = tl.load(B + pid_n * BN + tl.arange(0, BN))
    bias_b = tl.load(B + K + pid_n * BN + tl.arange(0, BN))
    acc_a += bias_a[None, :]
    acc_b += bias_b[None, :]
    res = acc_a * tl.sigmoid(acc_b)
    o_ptrs = OUT + offs_m[:, None] * K + pid_n * BN + tl.arange(0, BN)[None, :]
    tl.store(o_ptrs, res)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.dense = nn.Linear(in_features, in_features)

    def forward(self, x):
        M, K = x.shape
        K2 = K // 4
        dev = x.device
        out = torch.empty((M, K2), dtype=x.dtype, device=dev)
        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(K2), 32)
        BK = min(triton.next_power_of_2(K), 32)
        _sin_gemm_glu_kernel[(M // BM, K2 // BN)](
            x, self.dense.weight, self.dense.bias, out, M, K2,
            BM=BM, BN=BN, BK=BK)
        return out
