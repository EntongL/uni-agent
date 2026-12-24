import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_all_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N
    k_mask = offs_k < K

    # x: [BLOCK_M, BLOCK_K]
    x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                mask=m_mask[:, None] & k_mask[None, :], other=0.0)
    # w: [BLOCK_N, BLOCK_K]  (out_features, in_features)
    w = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :],
                mask=n_mask[:, None] & k_mask[None, :], other=0.0)

    # y[m, n] = sum_k x[m, k] * w[n, k]
    y = tl.sum(x[:, :, None] * w[None, :, :], axis=1)

    if HAS_BIAS:
        bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
        y += bias[None, :]

    # torch.all(x, dim=1): every element along N is truthy (nonzero).
    # Mask out-of-range N lanes so they do not affect the reduction.
    nonzero = tl.abs(y) > 0.0
    nonzero = tl.where(n_mask[None, :], nonzero, True)
    result = tl.min(nonzero.to(tl.int32), axis=1) == 1

    tl.store(out_ptr + offs_m, result, mask=m_mask)


def _run(x, w, b, has_bias):
    M, K = x.shape
    N = w.shape[0]
    out = torch.empty((M,), dtype=torch.bool, device=x.device)
    BLOCK_M = 16
    BLOCK_N = 16
    BLOCK_K = 16
    grid = (1,)
    _linear_all_kernel[grid](
        x, w, b, out, M, N, K,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        HAS_BIAS=has_bias,
        num_warps=4,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        has_bias = b is not None
        if not has_bias:
            b = torch.zeros((self.out_features,), device=x.device, dtype=x.dtype)
        return _run(x, w, b, has_bias)
