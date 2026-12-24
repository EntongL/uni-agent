import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_tanh_hardswish_linear_kernel(
    X_ptr,   # [M, K] fp32 input activations
    W_ptr,   # [N, K] fp32 linear weight (nn.Linear layout)
    B_ptr,   # [N]   fp32 linear bias
    OUT_ptr, # [M, N] fp32 output
    M, N, K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # out[m, n] = sum_k act(x[m, k]) * W[n, k] + B[n]
    # with act = nn.Hardswish()(nn.Tanh()(x)).
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
        x = tl.load(x_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
        # nn.Tanh computed in fp32 via the exp form (no tl.tanh in this Triton):
        #   tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)   ==  2 / sigmoid(2x) - 1
        e2x = tl.exp(2.0 * x)
        t = (e2x - 1.0) / (e2x + 1.0)
        # nn.Hardswish: x * relu6(x + 3) / 6  ->  t * clamp(t+3, 0, 6) / 6
        c = t + 3.0
        c = tl.maximum(c, 0.0)
        c = tl.minimum(c, 6.0)
        act = t * c / 6.0
        # W[n, k] gathered as a [BK, BN] tile (row k, col n) for tl.dot(act, w)
        w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]
        w = tl.load(w_ptrs, mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(act, w)

    bias = tl.load(B_ptr + offs_n, mask=n_mask, other=0.0)
    acc = acc + bias[None, :]

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.tanh = nn.Tanh()
        self.hardswish = nn.Hardswish()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.in_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 32
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_tanh_hardswish_linear_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
