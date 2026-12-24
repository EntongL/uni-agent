import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- fused Linear + GELU(exact/erf) + add-bias kernel -----------------------
# out[m, k] = gelu( sum_j x[m, j] * W[k, j] + lin_bias[k] ) + bias[k]
# W: (out_features, in_features), x: (M, in_features)
# gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
#
# All accumulation and math stay in fp32 (matching the fp32 torch reference),
# and the result is stored at the input element type WITHOUT an explicit .to()
# cast in the kernel -- Triton's backend performs the final element conversion.
@triton.jit
def _fused_linear_gelu_add(
    X_ptr,          # (M, K)
    W_ptr,          # (N, K)
    LB_ptr,         # (N,) linear bias
    B_ptr,          # (N,) added bias
    Out_ptr,        # (M, N)
    M, K, N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]  # (BK, BN)

    mask_m = offs_m < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, b)
        x_ptrs += BK
        w_ptrs += BK

    lb = tl.load(LB_ptr + offs_n)
    b = tl.load(B_ptr + offs_n)
    acc = acc + lb[None, :]

    # exact GELU
    c0 = 0.70710678118654752
    t = c0 * acc
    gelu = 0.5 * acc * (1.0 + tl.math.erf(t))

    out = gelu + b[None, :]
    out_ptrs = Out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        W = self.linear.weight          # (N, K)
        lin_bias = self.linear.bias     # (N,)
        bias = self.bias                # (N,)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 32
        BK = 32

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_linear_gelu_add[grid](
            x, W, lin_bias, bias, out,
            M, K, N,
            BM=BM, BN=BN, BK=BK,
        )
        return out
