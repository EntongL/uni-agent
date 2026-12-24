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

    # Mask for M dimension
    mask_m = rm < M
    mask_n = rn < N

    # X is (M, K), W is (N, K)
    # We compute out[m,n] = sum_k X[m,k] * W[n,k] + B[n]
    # For tl.dot: a (BLOCK_M, BLOCK_K) dot b (BLOCK_K, BLOCK_N)
    # a = X[rm, rk] -> shape (BLOCK_M, BLOCK_K)
    # b = W[rn, rk]^T -> shape (BLOCK_K, BLOCK_N), i.e., b[k,n] = W[n,k]

    x_ptrs = X + rm[:, None] * K + rk[None, :]
    w_ptrs = W + rn[None, :] * K + rk[:, None]

    x_mask = mask_m[:, None]  # (BLOCK_M, 1) broadcast to (BLOCK_M, BLOCK_K)
    w_mask = mask_n[None, :]  # (1, BLOCK_N) broadcast to (BLOCK_K, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(x_ptrs, mask=x_mask, other=0.0)
        b = tl.load(w_ptrs, mask=w_mask, other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    # Load bias: B is (N,)
    b_vals = tl.load(B + rn, mask=mask_n, other=0.0)
    acc += b_vals[None, :]

    # Apply exp and clip
    acc = tl.exp(acc * exp_scale)
    acc = tl.minimum(acc, clip_value)
    acc = tl.maximum(acc, 0.0)

    out_ptrs = Out + rm[:, None] * N + rn[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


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
        W = self.linear.weight.contiguous()  # (N, K)
        B = self.linear.bias.contiguous()    # (N,)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        # Fixed block sizes appropriate for this problem shape
        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 64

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
