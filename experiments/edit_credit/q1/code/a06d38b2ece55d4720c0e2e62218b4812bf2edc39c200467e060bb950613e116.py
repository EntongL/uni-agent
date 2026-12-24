import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_gemm(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    # x: (M, K) row major ; w: (N, K) row major (nn.Linear weight shape (out, in))
    # out[i, j] = max(0, sum_k x[i,k] * w[j,k] + b[j])
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for _k in tl.range(0, tl.cdiv(K, BLOCK_K)):
        k_base = _k * BLOCK_K
        kk = k_base + offs_k[None, :]
        km = (kk < K)
        xc = tl.load(x_ptr + offs_m[:, None] * K + kk,
                     mask=mask_m[:, None] & km, other=0.0)
        wc = tl.load(w_ptr + offs_n[:, None] * K + kk,
                     mask=mask_n[:, None] & km, other=0.0)
        acc += tl.dot(xc, tl.trans(wc))

    if HAS_BIAS:
        b_tile = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
        acc = acc + b_tile[None, :]

    acc = tl.maximum(acc, 0.0)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


def _pow2_ge16(n):
    v = 16
    nn = int(n)
    while v < nn:
        v *= 2
    return v


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        # Mirror reference parameter structure so state_dict keys match:
        # reference has self.linear (nn.Linear) -> linear.weight, linear.bias
        self.linear = nn.Linear(in_features, out_features, bias)
        self._in_features = in_features
        self._out_features = out_features
        self._has_bias = bias

    def forward(self, x):
        x = x.contiguous()
        M = int(x.shape[0])
        K = int(x.shape[1])
        N = int(self._out_features)
        w = self.linear.weight            # (N, K)
        has_bias = (self._has_bias and self.linear.bias is not None)
        b = self.linear.bias if has_bias else w  # dummy ptr when no bias
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        # block sizes via loops/if only (avoid max()/min() host calls)
        BLOCK_M = _pow2_ge16(M)
        if BLOCK_M > 128:
            BLOCK_M = 128
        BLOCK_N = _pow2_ge16(N)
        if BLOCK_N > 128:
            BLOCK_N = 128
        BLOCK_K = 16
        while (BLOCK_K < K) and (BLOCK_K < 64):
            BLOCK_K *= 2

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_relu_gemm[grid](
            x, w, b, out,
            M, N, K,
            HAS_BIAS=has_bias,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
