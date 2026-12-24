import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_gemm(
    x_ptr, w_ptr, b_ptr, out_ptr,
    K, N,
    BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W is [N, K]; W[n, k] is the n-th row, so W[offs_n, offs_k] is contiguous.
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        xk = tl.load(x_ptrs)                      # (BM, BK)
        wk = tl.load(w_ptrs)                      # (BN, BK)
        acc += tl.sum(xk[:, None, :] * wk[None, :, :], 2)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b_ptr + offs_n)
    acc += bias[None, :]

    # elu(x, alpha=1.0): x if x > 0 else expm1(x)
    elu = tl.where(acc > 0, acc, tl.exp(acc) - 1.0)
    # hardshrink(x, lambda=0.5): x if x < -0.5 or x > 0.5 else 0
    hs = tl.where((elu < -0.5) | (elu > 0.5), elu, 0.0)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, hs.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight
        bias = self.linear.bias
        M, K = x.shape
        N = w.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BK = 64
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_elu_hardshrink_gemm[grid](
            x, w, bias, out, K, N,
            BM=BM, BK=BK, BN=BN,
        )
        return out
