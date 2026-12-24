import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_bias_kernel(
    x_ptr,
    w_ptr,      # (N=out_features, K=in_features)  -> Linear weight (row-major)
    wb_ptr,     # (N,)   -> Linear bias
    bias_ptr,   # (N,)   -> extra bias param
    out_ptr,    # (M, N)
    M,
    N,
    K,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # x tile (M, K): element (m,k) at x_ptr + m*K + k
    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    # w tile (K, N): w row-major (N,K); element (k,n) at w_ptr + n*K + k
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    # Full fp32 GEMM via explicit per-element FMA + reduction over K.
    # BLOCK_SIZE_K=K makes this a single fully-serial fp32 reduction per
    # output -> rounding ~1e-8, i.e. exact-fp32 fidelity. No tl.dot used, so
    # the backend's fp16/TF32 matmul emulation path cannot cap precision.
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        xk = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
        wk = tl.load(w_ptrs, mask=n_mask[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(xk[:, :, None] * wk[None, :, :], axis=1)
        x_ptrs += BLOCK_SIZE_K
        w_ptrs += BLOCK_SIZE_K

    # Linear bias
    acc += tl.load(wb_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]
    # exact GELU: 0.5*x*(1+erf(x/sqrt(2)))
    acc = 0.5 * acc * (1.0 + tl.math.erf(acc * 0.70710678118654752440))
    # extra bias
    acc += tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.linear = nn.Linear(in_features, out_features)
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        W = self.linear.weight      # (N, K)
        wb = self.linear.bias       # (N,)
        bias = self.bias            # (N,)

        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        # K is a power of two (in_features=128). Single-iteration serial fp32
        # reduction over the whole K axis.
        BLOCK_SIZE_K = 128
        BLOCK_SIZE_M = 32
        BLOCK_SIZE_N = 32

        grid = (triton.cdiv(M, BLOCK_SIZE_M), triton.cdiv(N, BLOCK_SIZE_N))
        _linear_gelu_bias_kernel[grid](
            x, W, wb, bias, out,
            M, N, K,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            BLOCK_SIZE_K=BLOCK_SIZE_K,
        )
        return out
