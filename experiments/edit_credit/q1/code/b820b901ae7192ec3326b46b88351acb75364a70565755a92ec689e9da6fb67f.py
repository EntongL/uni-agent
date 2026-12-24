import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (same formulation as torch.nn.functional.selu).
# Inlined inside each @triton.jit kernel (Triton cannot call plain global funcs).
_SCALE = 1.0507009873554804934193349852946
_ALPHA = 1.0507009873554804934193349852946


# ---------------------------------------------------------------------------
# Fused per-row kernel: y[b] = mean_j( selu( sum_k x[b,k] W[j,k] + bias[j] ) )
# Grid is (batch,); each program loops over output-feature tiles.
# ---------------------------------------------------------------------------
@triton.jit
def _fused_selu_linear_mean_kernel(
    X, W, B, Y,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)

    x_ptrs = X + pid * stride_xm + tl.arange(0, BLOCK_K)[:, None] * stride_xk
    acc = tl.zeros((BLOCK_N,), dtype=X.dtype.element_ty)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        x = tl.load(x_ptrs, mask=mask_k[:, None], other=0.0)
        w_ptrs = W + tl.arange(0, BLOCK_N)[None, :] * stride_wn + offs_k[:, None] * stride_wk
        w = tl.load(w_ptrs, mask=mask_k[:, None], other=0.0)
        acc = tl.dot(x, w, acc)
        x_ptrs += BLOCK_K * stride_xk

    offs_n = tl.arange(0, BLOCK_N)
    b = tl.load(B + offs_n)
    s = _SCALE
    a = _ALPHA
    z = acc + b
    y = s * tl.where(z > 0, z, a * (tl.exp(z) - 1.0))
    mean = tl.sum(y) / N
    tl.store(Y + pid, mean)


# ---------------------------------------------------------------------------
# Generic GEMM: out[b, n] = sum_k x[b, k] W[n, k]  (W row-major [N, K])
# ---------------------------------------------------------------------------
@triton.jit
def _gemm_kernel(
    X, W, OUT,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = W + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for _ in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs)
        w = tl.load(w_ptrs)
        acc = tl.dot(x, w, acc)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    out_ptrs = OUT + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc)


# ---------------------------------------------------------------------------
# SELU activation over the [M, N] output tensor.
# ---------------------------------------------------------------------------
@triton.jit
def _selu_kernel(
    IN, OUT,
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(IN + offs, mask=mask)
    s = _SCALE
    a = _ALPHA
    y = s * tl.where(x > 0, x, a * (tl.exp(x) - 1.0))
    tl.store(OUT + offs, y, mask=mask)


# ---------------------------------------------------------------------------
# Row-mean: y[b] = mean_j z[b, j]
# ---------------------------------------------------------------------------
@triton.jit
def _rowmean_kernel(
    Z, Y,
    N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    base = Z + pid * N
    acc = tl.zeros((BLOCK,), dtype=Z.dtype.element_ty)
    for j0 in range(0, N, BLOCK):
        offs = j0 + tl.arange(0, BLOCK)
        mask = offs < N
        acc += tl.load(base + offs, mask=mask, other=0.0)
    tl.store(Y + pid, tl.sum(acc) / N)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        # keep the reference's attribute shape for compatibility
        self.register_buffer("weight", self.linear.weight)
        self.register_buffer("bias", self.linear.bias)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features

        x = x.contiguous()
        W = self.linear.weight.contiguous()
        bias = self.linear.bias.contiguous()

        if M <= 32:
            y = torch.empty((M,), dtype=x.dtype, device=x.device)
            BLOCK_K = max(16, min(K, 128))
            BLOCK_K = triton.next_power_of_2(BLOCK_K)
            BLOCK_N = triton.next_power_of_2(N)
            _fused_selu_linear_mean_kernel[(M,)](
                x, W, bias, y,
                M, N, K,
                x.stride(0), x.stride(1),
                W.stride(0), W.stride(1),
                BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            )
            return y

        # GEMM -> SELU -> row-mean
        gemm_out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_M = 32
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _gemm_kernel[grid](
            x, W, gemm_out,
            M, N, K,
            x.stride(0), x.stride(1),
            W.stride(0), W.stride(1),
            gemm_out.stride(0), gemm_out.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        act = torch.empty((M, N), dtype=x.dtype, device=x.device)
        total = M * N
        BLOCK = 1024
        _selu_kernel[(triton.cdiv(total, BLOCK),)](gemm_out, act, total, BLOCK=BLOCK)

        y = torch.empty((M,), dtype=x.dtype, device=x.device)
        _rowmean_kernel[(M,)](act, y, N, BLOCK=triton.next_power_of_2(N))
        return y
