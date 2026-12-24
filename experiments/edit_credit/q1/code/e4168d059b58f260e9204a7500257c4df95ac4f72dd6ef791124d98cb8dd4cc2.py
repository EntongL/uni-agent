import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_add_kernel(
    X_ptr, W_ptr, B_ptr, BIAS_ptr, OUT_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    HAS_WB: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W is stored row-major as [N, K]; W[n, k]
    w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=(offs_m[:, None] < M), other=0.0)
        b = tl.load(w_ptrs, mask=(offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK

    if HAS_WB:
        wbt = tl.load(B_ptr + offs_n, mask=(offs_n < N), other=0.0)
        acc += wbt[None, :]

    # GELU (exact, tanh approximation of erf form)
    x = acc
    sqrt2 = 1.4142135623730951
    cdf = 0.5 * (1.0 + tl.math.erf(x / sqrt2))
    acc = x * cdf

    # add residual bias
    bias = tl.load(BIAS_ptr + offs_n, mask=(offs_n < N), other=0.0)
    acc += bias[None, :]

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT_ptr.dtype.element_ty),
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        W = self.linear.weight
        N = W.shape[0]
        B = self.linear.bias
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = 16 if M < 16 else 64
        BN = 32
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_gelu_add_kernel[grid](
            x, W, B, self.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
            HAS_WB=B is not None,
        )
        return out
