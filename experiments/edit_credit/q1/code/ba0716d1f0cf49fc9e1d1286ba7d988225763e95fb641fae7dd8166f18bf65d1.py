import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Portable GEMM via a K-reduction (tl.sum) instead of tl.dot, because the
    # BiSheng/Ascend backend lowers tl.dot through low-precision tensor cores
    # that do not meet the required fp32 accuracy here.  All accumulation is
    # done in fp32.  Blocks are kept small so the broadcasted
    # [BLOCK_M, BLOCK_K, BLOCK_N] intermediate fits the device uniform buffer.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)      # [BM, BK]
        b = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)      # [BN, BK]
        bt = tl.trans(b)                                                         # [BK, BN]
        # acc[m, n] += sum_k a[m, k] * b[n, k]
        acc += tl.sum(a[:, :, None] * bt[None, :, :], axis=1)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    bias = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    x = acc + bias[None, :]

    # tanh in fp32
    e = tl.exp(-2.0 * x)
    tanh_x = 2.0 / (e + 1.0) - 1.0
    u = tanh_x
    # gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
    sh = 0.7071067811865476
    v2 = sh * sh * u * u
    e2 = tl.exp(-v2)
    erf_v = 1.0 - e2
    y = 0.5 * u * (1.0 + erf_v)

    out_ptrs = OUT_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, y.to(OUT_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight
        b = self.linear.bias
        M, K = x.shape
        N = w.shape[0]
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_M = 8
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_tanh_gelu_kernel[grid](
            x, w, b, out,
            M, N, K,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
