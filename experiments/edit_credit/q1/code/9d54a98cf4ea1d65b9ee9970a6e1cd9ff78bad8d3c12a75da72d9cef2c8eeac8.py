import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_gemm_kernel(
    X, W, LB, B, OUT,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BK)):
        kk = _k * BK + offs_k
        a_ptrs = X + offs_m[:, None] * K + kk[None, :]
        a = tl.load(a_ptrs)
        a = 1.0 / (1.0 + tl.exp(-a))
        w_ptrs = W + offs_n[None, :] * K + kk[:, None]
        w = tl.load(w_ptrs)
        prod = a[:, None, :] * w[None, :, :]
        acc += tl.sum(prod, axis=2)

    lb = tl.load(LB + offs_n)
    b = tl.load(B + offs_n)
    acc += lb[None, :] + b[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.linear = nn.Linear(input_size, input_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M, K = x.shape
        W = self.linear.weight
        LB = self.linear.bias
        B = self.bias
        N = W.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = min(64, max(1, triton.next_power_of_2(M)))
        BN = min(64, max(1, triton.next_power_of_2(N)))
        BK = min(32, max(1, triton.next_power_of_2(K)))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _sigmoid_gemm_kernel[grid](x, W, LB, B, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
