import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Grid: (M // BLOCK_M, N // BLOCK_N). Each program computes a BLOCK_M x
    # BLOCK_N tile of the Linear output for one output-column block, applies
    # GELU in-place, and writes the (unnormalized) result.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    b_ptrs = W_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs).to(tl.float32)
        bmat = tl.load(b_ptrs).to(tl.float32)
        acc = tl.dot(a, bmat, acc)
        a_ptrs += BLOCK_K * stride_xk
        b_ptrs += BLOCK_K * stride_wk

    # Add bias (broadcast over the row block).
    bias = tl.load(B_ptr + offs_n).to(tl.float32)
    acc = acc + bias[None, :]

    # GELU (exact, matches torch.nn.GELU): 0.5 * x * (1 + erf(x / sqrt(2)))
    acc = 0.5 * acc * (1.0 + tl.erf(acc * 0.7071067811865476))

    o_ptrs = OUT_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(o_ptrs, acc)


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
    # full N (looping in BLOCK_N tiles). out = row / (||row||_p + eps).
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    is2 = p == 2.0
    norm = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask = offs_n < N
        ptrs = OUT_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        val = tl.load(ptrs, mask=mask[None, :], other=0.0).to(tl.float32)
        term = tl.where(is2, val * val, tl.math.exp(p * tl.math.log(tl.abs(val) + 1e-30)))
        norm += tl.sum(term, axis=1)
    norm = tl.where(is2, tl.math.sqrt(norm), tl.math.exp((1.0 / p) * tl.math.log(norm)))
    norm = tl.where(norm == 0.0, 1.0, norm)

    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask = offs_n < N
        ptrs = OUT_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        val = tl.load(ptrs, mask=mask[None, :], other=0.0).to(tl.float32)
        val = val / norm[:, None]
        tl.store(ptrs, val, mask=mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, embedding_dim, p):
        super().__init__()
        self.linear = nn.Linear(input_size, embedding_dim)
        self.p = p

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        M, K = x.shape
        N = weight.shape[0]

        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 32
        grid = (M // BLOCK_M, N // BLOCK_N)
        _linear_gelu_kernel[grid](
            x, weight, bias, out,
            M, N, K,
            x.stride(0), x.stride(1),
            weight.stride(0), weight.stride(1),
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
