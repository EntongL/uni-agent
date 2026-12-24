import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- Kernel 1: GEMM  y = X @ W^T + b  (small tiles to limit local memory) ----
@triton.jit
def _gemm_kernel(
    X, W, B, Y,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid % grid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = W + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, b)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    b_val = tl.load(B + offs_n)
    acc += b_val[None, :]

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=mask)


# ---- Kernel 2: column mean/var (Welford) over the batch ----
@triton.jit
def _stats_kernel(Y, Mean, Var,
                  M, N,
                  BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    nmask = offs_n < N

    mean = tl.zeros((BLOCK_N,), dtype=tl.float32)
    m2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    count = 0.0

    for m0 in range(0, M, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
        mask = (offs_m[:, None] < M) & nmask[None, :]
        y = tl.load(y_ptrs, mask=mask, other=0.0).to(tl.float32)

        col_mean = tl.sum(y, axis=0) / BLOCK_M
        delta = y - col_mean[None, :]
        col_m2 = tl.sum(delta * delta, axis=0)

        new_count = count + BLOCK_M
        delta_mean = (col_mean - mean) / new_count
        mean = mean + delta_mean * BLOCK_M
        m2 = m2 + col_m2 + delta_mean * delta_mean * count * BLOCK_M
        count = new_count

    var = m2 / count
    tl.store(Mean + offs_n, mean, mask=nmask)
    tl.store(Var + offs_n, var, mask=nmask)


# ---- Kernel 3: normalize + GELU + ReLU (row-tiled, fixed grid of 256) ----
@triton.jit
def _norm_act_kernel(
    Y, Mean, InvStd, Beta, Gamma, Out,
    M, N, n_rows,
    BLOCK_ROWS: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for r0 in range(pid * BLOCK_ROWS, n_rows, nprog * BLOCK_ROWS):
        offs_r = r0 + tl.arange(0, BLOCK_ROWS)
        offs_c = tl.arange(0, BLOCK_N)
        rmask = offs_r < M
        cmask = offs_c < N
        mask = rmask[:, None] & cmask[None, :]

        y = tl.load(Y + offs_r[:, None] * N + offs_c[None, :],
                    mask=mask, other=0.0).to(tl.float32)

        mu = tl.load(Mean + offs_c, mask=cmask, other=0.0)
        iv = tl.load(InvStd + offs_c, mask=cmask, other=0.0)
        beta = tl.load(Beta + offs_c, mask=cmask, other=0.0)
        gamma = tl.load(Gamma + offs_c, mask=cmask, other=0.0)

        xhat = (y - mu[None, :]) * iv[None, :]
        out = gamma[None, :] * xhat + beta[None, :]
        # GELU (tanh approximation)
        out = 0.5 * out * (1.0 + tl.erf(out * 0.7071067811865476))
        # ReLU
        out = tl.maximum(out, 0.0)

        tl.store(Out + offs_r[:, None] * N + offs_c[None, :],
                 out.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.batch_norm = nn.BatchNorm1d(out_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.gemm.out_features
        dev = x.device

        W = self.gemm.weight
        b = self.gemm.bias

        y = torch.empty((M, N), device=dev, dtype=x.dtype)

        BLOCK_M, BLOCK_N, BLOCK_K = 32, 32, 32
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _gemm_kernel[grid](
            x, W, b, y, M, N, K,
            x.stride(0), x.stride(1),
            W.stride(0), W.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        mean = torch.empty(N, device=dev, dtype=torch.float32)
        var = torch.empty(N, device=dev, dtype=torch.float32)
        eps = self.batch_norm.eps
        BLOCK_N2 = 128
        _stats_kernel[(triton.cdiv(N, BLOCK_N2),)](
            y, mean, var, M, N,
            BLOCK_N=BLOCK_N2, BLOCK_M=64,
        )
        inv_std = torch.rsqrt(var + eps)

        beta = self.batch_norm.bias
        gamma = self.batch_norm.weight

        out = torch.empty((M, N), device=dev, dtype=x.dtype)
        BLOCK_ROWS = 8
        BLOCK_N3 = 128
        _norm_act_kernel[(256,)](
            y, mean, inv_std, beta, gamma, out,
            M, N, M,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_N=BLOCK_N3,
        )
        return out
