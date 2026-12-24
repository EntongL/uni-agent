import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(
    X, W, B, Y,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_ym, stride_yn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = X + (offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk)
    # W is [N, K] (nn.Linear weight). We need w^T[k, n] -> W[n, k], so b[k, n] = W[n, k].
    b_ptrs = W + (offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_xk
        b_ptrs += BLOCK_K * stride_wk

    b_vals = tl.load(B + offs_n).to(tl.float32)
    lin = acc + b_vals[None, :]

    # elu: x if x > 0 else alpha*(exp(x)-1), alpha=1.0
    pos = lin > 0.0
    elu = tl.where(pos, lin, tl.exp(lin) - 1.0)

    # hardshrink: 0 if |x| <= lambda else x, lambda=0.5
    y = tl.where(tl.abs(elu) > 0.5, elu, 0.0)

    y = y.to(Y.dtype.element_ty)
    y_ptrs = Y + (offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn)
    tl.store(y_ptrs, y)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self._weight = self.linear.weight
        self._bias = self.linear.bias

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.linear.out_features

        Y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_K = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_elu_hardshrink_kernel[grid](
            x, self._weight, self._bias, Y,
            M, N, K,
            x.stride(0), x.stride(1),
            self._weight.stride(0), self._weight.stride(1),
            Y.stride(0), Y.stride(1),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return Y
