import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_linear_kernel(X, W, B, Y,
                       M, N, K,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                       HAS_BIAS: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    rm_mask = rm < M
    rn_mask = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)

    rk = tl.arange(0, BLOCK_K)
    for k in range(0, K, BLOCK_K):
        k_mask = (k + rk) < K
        # x is (M, K), we want (-x)[m, k]
        x_ptrs = X + (rm[:, None] * K) + (k + rk)[None, :]
        x_mask = rm_mask[:, None] & k_mask[None, :]
        a = tl.load(x_ptrs, mask=x_mask, other=0.)
        # W is (N, K), we want W[n, k]
        w_ptrs = W + (rn[None, :] * K) + (k + rk)[:, None]
        w_mask = rn_mask[None, :] & k_mask[:, None]
        bmat = tl.load(w_ptrs, mask=w_mask, other=0.)
        acc += tl.dot(a, tl.trans(bmat))

    # acc[m, n] = sum_k x[m,k]*W[n,k] = x @ W^T
    # We want (-x) @ W^T + b = -acc + b
    acc = -acc

    if HAS_BIAS:
        bias_ptrs = B + rn
        bias = tl.load(bias_ptrs, mask=rn_mask, other=0.)
        acc += bias[None, :]

    y_ptrs = Y + (rm[:, None] * N) + rn[None, :]
    y_mask = rm_mask[:, None] & rn_mask[None, :]
    tl.store(y_ptrs, acc, mask=y_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        # Replicate parameter init compatible-with-ref via same module? We need params.
        # Construct Linear to obtain W,b identically named but register our own views.
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        W = self.linear.weight  # (N, K)
        b = self.linear.bias    # (N,)
        K = self.in_features
        N = self.out_features
        M = x.numel() // K
        x2 = x.reshape(M, K)
        y = torch.empty((M, N), device=x.device, dtype=x2.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 16)
        BLOCK_N = min(triton.next_power_of_2(N), 32)
        BLOCK_K = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _neg_linear_kernel[grid](x2, W, b if self.has_bias else x2, y,
                                 M, N, K,
                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
                                 HAS_BIAS=self.has_bias)
        return y.reshape(x.shape)
