import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_lt_kernel(X, W, B, BIAS, OUT,
                      M, N, K,
                      BLOCK_M: tl.constexpr,
                      BLOCK_N: tl.constexpr,
                      BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(x_ptrs)          # (BLOCK_M, BLOCK_K)
        b = tl.load(w_ptrs)          # (BLOCK_K, BLOCK_N)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    lin_bias = tl.load(B + offs_n)   # nn.Linear bias
    acc += lin_bias[None, :]

    bias = tl.load(BIAS + offs_n)    # module self.bias
    result = (acc < bias[None, :])
    result = result.to(OUT.dtype.element_ty)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        W = self.linear.weight  # (N, K)
        B = self.linear.bias    # (N,)
        bias = self.bias        # (N,)

        out = torch.empty(M * N, device=x.device, dtype=torch.bool)

        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_lt_kernel[grid](x, W, B, bias, out, M, N, K,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
