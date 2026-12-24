import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_div_kernel(X, D, OUT,
                        M, C, K,
                        BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    # fully explicit 1D elementwise index, no broadcast indexing
    idx = offs_m * K + offs_k
    m_mask = offs_m < M
    k_mask = offs_k < K

    x = tl.load(X + idx, mask=m_mask & k_mask)
    d = tl.load(D + offs_m // C, mask=m_mask)   # per-channel divisor value
    # clamp the near-zero divisor magnitude so sigmoid/d stays finite (matches
    # the framework, which produces no Inf); inactive where |d| >= 1e-6.
    dd = tl.maximum(tl.abs(d), 1e-6)
    dd = tl.where(d < 0, -dd, dd)
    out = tl.sigmoid(x) / dd
    tl.store(OUT + idx, out, mask=m_mask & k_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, divisor_shape):
        super().__init__()
        self.divisor = nn.Parameter(torch.randn(divisor_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        x2 = x.contiguous()
        out = torch.empty_like(x2)
        d = self.divisor.reshape(C)

        M = B * C
        K = H * W
        BLOCK_M = 1
        BLOCK_K = 1024
        grid = (M, triton.cdiv(K, BLOCK_K))
        _sigmoid_div_kernel[grid](x2, d, out, M, C, K,
                                  BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return out
