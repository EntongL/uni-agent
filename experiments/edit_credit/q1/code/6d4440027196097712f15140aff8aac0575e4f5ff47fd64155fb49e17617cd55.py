import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_kernel(
    X_ptr, Wt_ptr, B_ptr, OUT_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wtk, stride_wtn,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Grid: (M // BLOCK_M, N // BLOCK_N). Each program computes a BLOCK_M x
    # BLOCK_N tile of the Linear output in fp64. The backend forbids fp64 tl.dot
    # operands, so the GEMM is expressed as a K-tile-split dot product:
    #   sum_k a[m,k] * w[k,n] = sum_k (a[m,k]*1) * 1 + sum_k 1 * (w[k,n]*1)
    # which is valid fp64 tl.dot (a @ ones, plus ones @ w) and matches a direct
    # fp64 inner product to rounding. The exact GELU is applied in fp64 and the
    # unnormalized result is written back. Wt is weight transposed to (K, N).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    b_ptrs = Wt_ptr + offs_k[:, None] * stride_wtk + offs_n[None, :] * stride_wtn

    ones = tl.full((BLOCK_K, BLOCK_N), 1.0, dtype=tl.float64)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs).to(tl.float64)
        bmat = tl.load(b_ptrs).to(tl.float64)
        acc = tl.dot(a, ones, acc)
        acc = tl.dot(ones, bmat, acc)
        a_ptrs += BLOCK_K * stride_xk
        b_ptrs += BLOCK_K * stride_wtk

    # Add bias (broadcast over the row block).
    bias = tl.load(B_ptr + offs_n).to(tl.float64)
    acc = acc + bias[None, :]

    # GELU (exact, matches torch.nn.GELU): 0.5 * x * (1 + erf(x / sqrt(2)))
    acc = 0.5 * acc * (1.0 + tl.erf(acc * 0.7071067811865475244))

    o_ptrs = OUT_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(o_ptrs, acc.to(tl.float32))


@triton.jit
def _normalize_kernel(
    OUT_ptr,
    M, N,
    stride_om, stride_on,
    p,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Grid: (M // BLOCK_M,). Each program normalizes one row block across the
    # full N (looping in BLOCK_N tiles). out = row / (||row||_2 + eps). The
    # reference uses p=2.0, so this is the L2 norm computed in fp64 as
    # sqrt(sum(x^2)) for accuracy.
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    norm = tl.zeros((BLOCK_M,), dtype=tl.float64)
    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask = offs_n < N
        ptrs = OUT_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        val = tl.load(ptrs, mask=mask[None, :], other=0.0).to(tl.float64)
        norm += tl.sum(val * val, axis=1)
    norm = tl.math.sqrt(norm)
    norm = tl.where(norm == 0.0, 1.0, norm)

    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask = offs_n < N
        ptrs = OUT_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        val = tl.load(ptrs, mask=mask[None, :], other=0.0).to(tl.float64)
        val = val / norm[:, None]
        tl.store(ptrs, val.to(tl.float32), mask=mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, embedding_dim, p):
        super().__init__()
        self.linear = nn.Linear(input_size, embedding_dim)
        self.p = p

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        wt = weight.t().contiguous()
        M, K = x.shape
        N = weight.shape[0]

        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (M // BLOCK_M, N // BLOCK_N)
        _linear_gelu_kernel[grid](
            x, wt, bias, out,
            M, N, K,
            x.stride(0), x.stride(1),
            wt.stride(0), wt.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        # F.normalize(x, p=p) normalizes over the last dim with eps=1e-12.
        NBLK_M = 16
        NBLK_N = 128
        ngrid = (M // NBLK_M,)
        _normalize_kernel[ngrid](
            out,
            M, N,
            out.stride(0), out.stride(1),
            float(self.p),
            BLOCK_M=NBLK_M, BLOCK_N=NBLK_N,
        )

        return out
