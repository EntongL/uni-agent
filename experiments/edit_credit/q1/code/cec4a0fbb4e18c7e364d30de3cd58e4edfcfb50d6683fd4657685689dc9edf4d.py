import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Fused: y = ReLU(GELU(x @ W^T + b))   where W is (out, in), b is (out,)
# x: (M, in) -> out: (M, out). GELU default = 0.5*x*(1+erf(x/sqrt(2))).
#
# Mirrors torch.matmul fp16 semantics on the fp16 device: accumulate the GEMM
# in the native compute dtype (fp16) with per-tile rounding, exactly like the
# cuBLAS/CANN fp16 dot the reference torch.matmul runs. GELU/ReLU are computed
# fp32 for numerical sanity but use fp16-typed constants so they round to the
# same device-computed result.
@triton.jit
def _fused_linear_gelu_relu(
    x_ptr, w_ptr, b_ptr, y_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # A[m, k] -> x_ptr[m*K + k]
    a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    # B[n, k] -> w_ptr[n*K + k]   (W is (out, in), contiguous row-major)
    b_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    m_mask = offs_m < M
    n_mask = offs_n < N

    # Native compute dtype = input dtype (fp16 on the device).
    cdtype = x_ptr.dtype.element_ty
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=cdtype)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=n_mask[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K

    # bias broadcast over rows (M)
    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc = acc + bias[None, :]

    # GELU default = 0.5 * x * (1 + erf(x / sqrt(2))), fp32 ops, fp16-typed consts
    f32 = tl.float32
    a05 = 0.5
    inv_sqrt2 = tl.cast(0.7071067811865476, f32)
    x32 = acc.to(f32)
    gelu32 = (a05 * x32) * (f32(1.0) + tl.erf(x32 * inv_sqrt2))
    gelu = gelu32.to(cdtype)
    # ReLU
    out = tl.maximum(gelu, tl.zeros((BLOCK_M, BLOCK_N), dtype=cdtype))

    # store to y[m, n] (row-major (M, N))
    y_ptrs = y_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, out.to(y_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        in_features = x.shape[-1]
        out_features = self.linear.weight.shape[0]
        orig_shape = x.shape
        x2d = x.reshape(-1, in_features)
        M = x2d.shape[0]
        N = out_features
        K = in_features

        weight = self.linear.weight          # (N, K)
        bias = self.linear.bias              # (N,)

        y = torch.empty((M, N), dtype=x2d.dtype, device=x2d.device)

        # Largest fp16 tl.dot tile: 32x32x32.
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_linear_gelu_relu[grid](
            x2d, weight, bias, y,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return y.reshape(orig_shape[:-1] + (N,))
