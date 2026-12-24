import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_exp_clip_kernel(
    X, W, B, Out,
    M, N, K,
    exp_scale, clip_value,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    # X is (M, K), W is (N, K) so we compute X @ W^T
    # X pointer: X + rm[:, None] * K + rk[None, :]
    x_ptrs = X + rm[:, None] * K + rk[None, :]
    # W pointer: W + rn[:, None] * K + rk[None, :]  (W is out_features x in_features)
    w_ptrs = W + rn[None, :] * K + rk[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, b)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K * 1  # W is (N,K), we move along K for columns

    # Load bias
    b_vals = tl.load(B + rn)
    acc += b_vals[None, :]

    # Apply exp and clip
    acc = tl.exp(acc * exp_scale)
    acc = tl.minimum(acc, clip_value)
    acc = tl.maximum(acc, 0.0)

    out_ptrs = Out + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clip_value, exp_scale):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.clip_value = clip_value
        self.exp_scale = exp_scale
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        x = x.contiguous()
        W = self.linear.weight  # (N, K)
        B = self.linear.bias    # (N,)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 16)
        BLOCK_N = min(triton.next_power_of_2(N), 16)
        BLOCK_K = min(triton.next_power_of_2(K), 32)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_exp_clip_kernel[grid](
            x, W, B, out,
            M, N, K,
            self.exp_scale, self.clip_value,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
