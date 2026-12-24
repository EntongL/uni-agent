import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_linear_expm1_kernel(
    X, W, B, Out,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = rm < M
    mask_n = rn < N

    # accumulate x @ W^T where W is (N, K) i.e. (out_features, in_features)
    # output[i, j] = sum_k x[i, k] * W[j, k]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)
        a = tl.load(X + rm[:, None] * K + rk[None, :], mask=mask_m[:, None], other=0)
        b = tl.load(W + rn[:, None] * K + rk[None, :], mask=mask_n[:, None], other=0)
        acc += tl.dot(a, b.T)

    bias = tl.load(B + rn, mask=mask_n, other=0)
    result = acc + bias[None, :]
    # silu: x * sigmoid(x)
    result = result * tl.sigmoid(result)
    # expm1: exp(x) - 1
    result = tl.exp(result) - 1

    tl.store(Out + rm[:, None] * N + rn[None, :], result, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x_flat = x.reshape(-1, self.linear.in_features)
        out = torch.empty_like(x_flat)
        M, N, K = x_flat.shape[0], self.linear.out_features, self.linear.in_features
        grid = (triton.cdiv(M, 32), triton.cdiv(N, 32))
        _silu_linear_expm1_kernel[grid](
            x_flat, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BLOCK_M=32, BLOCK_N=32, BLOCK_K=32,
        )
        return out.reshape(x.shape)
