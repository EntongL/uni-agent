import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_relu_softplus_kernel(
    X_ptr, W_ptr, B_ptr, Y_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # out[m, n] = softplus(relu(sum_k X[m, k] * W[n, k] + B[n]))
    # X: (M, K) row-major, W: (N, K) row-major (Linear weight), B: (N,).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=X_ptr.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BK)):
        kmask_k = offs_k < K
        x = tl.load(x_ptrs, mask=mask_m[:, None] & kmask_k[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[:, None] & kmask_k[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]

    # relu = max(acc, 0); relu >= 0 => 1 + exp(-relu) in [1, 2]; tl.log is safe.
    relu = tl.maximum(acc, 0.0)
    term = tl.log(1.0 + tl.exp(-relu))
    y = relu + term

    y_ptrs = Y_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, y, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear1 = nn.Linear(in_features, 512)

    def forward(self, x):
        M, K = x.shape
        N = self.linear1.weight.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        W = self.linear1.weight
        B = self.linear1.bias
        BM = 64
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_linear_relu_softplus_kernel[grid](
            x, W, B, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
